import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import torch
import torch.nn as nn
import numpy as np
from collections import deque
from config import (
    SEQ_LEN, OBS_DIM, DT_HOURS, STEPS_PER_SOL,
    LEARNING_RATE, BATCH_SIZE, EPOCHS, MAX_EPISODE_SOLS,
    RL_GAMMA, RL_GAE_LAMBDA, RL_CLIP_EPSILON,
    RL_ENTROPY_COEF, RL_VALUE_COEF, RL_MAX_GRAD_NORM,
    CHECKPOINT_DIR, NUM_ENVS,
)
from sim.environment import HabitatEnv
from agent.model import ActorCritic


class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()

    def __len__(self):
        return len(self.states)


def compute_gae(rewards, values, dones, gamma, lam):
    advantages = []
    gae = 0.0
    values = values + [0.0]
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
        gae = delta + gamma * lam * (1 - dones[t]) * gae
        advantages.insert(0, gae)
    returns = [v + a for v, a in zip(values[:-1], advantages)]
    return advantages, returns


def train(resume_path=None, num_epochs=EPOCHS):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    agent = ActorCritic().to(device)
    if resume_path:
        old_ckpt = torch.load(resume_path, map_location=device)
        agent.load_state_dict(old_ckpt, strict=True)
        print(f"Loaded checkpoint: {resume_path}")
    optimizer = torch.optim.Adam(
        [p for p in agent.parameters() if p.requires_grad], lr=LEARNING_RATE
    )

    num_envs = NUM_ENVS
    envs = [HabitatEnv(seed=s, mode='hybrid') for s in range(42, 42 + num_envs)]
    obs_histories = [deque(maxlen=SEQ_LEN) for _ in range(num_envs)]
    obss = [e.reset() for e in envs]
    for i in range(num_envs):
        for _ in range(SEQ_LEN):
            obs_histories[i].append(obss[i])

    rollout_steps = 256
    total_steps = 0
    episode_rewards = [0.0] * num_envs
    epoch_survival_sols = []
    best_max_sol = 0

    for epoch in range(num_epochs):
        buffer = RolloutBuffer()
        epoch_survival_sols = []

        for _ in range(rollout_steps):
            for i in range(num_envs):
                obs_seq = torch.FloatTensor(np.array(obs_histories[i])).unsqueeze(0).to(device)
                with torch.no_grad():
                    action, log_prob, value = agent.get_action(obs_seq)

                next_obs, reward, done, info = envs[i].step(action.squeeze(0).cpu().numpy())
                episode_rewards[i] += reward

                buffer.states.append(obs_histories[i].copy())
                buffer.actions.append(action.squeeze(0).cpu().numpy())
                buffer.rewards.append(reward)
                buffer.dones.append(done)
                buffer.log_probs.append(log_prob.item())
                buffer.values.append(value.item())

                obs_histories[i].append(next_obs)
                obss[i] = next_obs

                if done:
                    print(f"Env {i} died at sol {info['sol']}: "
                          f"O2={info['o2_mbar']:.0f} CO2={info['co2_mbar']:.1f} "
                          f"Temp={info['temp_c']:.1f}C Batt={info['battery_kwh']:.0f}")
                    obs_histories[i].clear()
                    obss[i] = envs[i].reset()
                    for _ in range(SEQ_LEN):
                        obs_histories[i].append(obss[i])
                    episode_rewards[i] = 0.0
                    current_sol = info.get("sol", 0)
                    if current_sol > 0:
                        epoch_survival_sols.append(current_sol)

        total_steps += rollout_steps * num_envs

        # Convert buffer to tensors
        states_t = torch.FloatTensor(np.array(buffer.states))
        actions_t = torch.FloatTensor(np.array(buffer.actions))
        rewards_t = torch.FloatTensor(buffer.rewards)
        dones_t = torch.FloatTensor(buffer.dones)
        old_log_probs_t = torch.FloatTensor(buffer.log_probs)

        # Compute advantages
        advantages, returns = compute_gae(
            buffer.rewards, buffer.values, buffer.dones, RL_GAMMA, RL_GAE_LAMBDA
        )
        advantages_t = torch.FloatTensor(advantages)
        returns_t = torch.FloatTensor(returns)

        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # PPO update
        indices = np.arange(len(buffer))
        for _ in range(3):
            np.random.shuffle(indices)
            for start in range(0, len(buffer), BATCH_SIZE):
                batch_idx = indices[start:start + BATCH_SIZE]
                batch_states = states_t[batch_idx].to(device)
                batch_actions = actions_t[batch_idx].to(device)
                batch_old_log_probs = old_log_probs_t[batch_idx].to(device)
                batch_advantages = advantages_t[batch_idx].to(device)
                batch_returns = returns_t[batch_idx].to(device)

                log_probs, entropy, values = agent.evaluate(batch_states, batch_actions)
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - RL_CLIP_EPSILON, 1.0 + RL_CLIP_EPSILON) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.MSELoss()(values, batch_returns)
                entropy_loss = -entropy.mean()

                loss = policy_loss + RL_VALUE_COEF * value_loss + RL_ENTROPY_COEF * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), RL_MAX_GRAD_NORM)
                optimizer.step()

        buffer.clear()
        max_sol = max(epoch_survival_sols) if epoch_survival_sols else 0
        mean_reward = np.mean([r for r in episode_rewards if r != 0] or [0])

        alive_sols = [envs[i].sol for i in range(num_envs)]
        max_alive = max(alive_sols)

        print(f"Epoch {epoch+1}/{num_epochs} | Steps: {total_steps} | "
              f"Mean reward: {mean_reward:.1f} | "
              f"Death sol: {max_sol} | Alive: {max_alive} | "
              f"Policy loss: {policy_loss.item():.3f} | "
              f"Value loss: {value_loss.item():.3f}")

        checkpoint_sol = max(max_sol, max_alive)
        if (epoch + 1) % 5 == 0:
            path = f"{CHECKPOINT_DIR}/habitat_epoch_{epoch+1}.pt"
            torch.save(agent.state_dict(), path)
            print(f"Saved checkpoint: {path}")
            if checkpoint_sol > best_max_sol:
                best_max_sol = checkpoint_sol
                torch.save(agent.state_dict(), f"{CHECKPOINT_DIR}/best.pt")
                print(f"New best max sol: {best_max_sol}")

    torch.save(agent.state_dict(), f"{CHECKPOINT_DIR}/habitat_final.pt")
    print(f"Training complete. Best max sol: {best_max_sol}")
    return agent


def run_demo(agent_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = ActorCritic().to(device)
    if agent_path:
        agent.load_state_dict(torch.load(agent_path, map_location=device))
    agent.eval()

    env = HabitatEnv(seed=99)
    obs = env.reset()
    obs_history = deque(maxlen=SEQ_LEN)
    for _ in range(SEQ_LEN):
        obs_history.append(obs)

    total_reward = 0.0
    for step in range(5000):
        obs_seq = torch.FloatTensor(np.array(obs_history)).unsqueeze(0).to(device)
        with torch.no_grad():
            action, _, _ = agent.get_action(obs_seq, deterministic=True)
        obs, reward, done, info = env.step(action.squeeze(0).cpu().numpy())
        obs_history.append(obs)
        total_reward += reward

        if step % 100 == 0:
            env.render()

        if done:
            print(f"Demo ended at step {step}, sol {info['sol']}")
            break

    print(f"Demo total reward: {total_reward:.1f}")
    return total_reward


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        run_demo(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        train()
