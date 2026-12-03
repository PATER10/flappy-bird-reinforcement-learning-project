import argparse
import csv
import os
import numpy as np
import matplotlib.pyplot as plt

from env import FlappyUnityEnv
from baseline_agent import RandomAgent, HeuristicAgent
from dqn_agent import DQNAgent


def evaluate_agent(env: FlappyUnityEnv, agent, episodes: int = 20, is_dqn: bool = False):
    rewards, scores, lengths = [], [], []
    for _ in range(episodes):
        state = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0
        while not done:
            action = agent.select_action(state, eval_mode=True) if is_dqn else agent.select_action(state)
            state, reward, done, info = env.step(action)
            ep_reward += reward
            steps += 1
        rewards.append(ep_reward)
        scores.append(info["score"])
        lengths.append(steps)

    success_rate = sum(1 for s in scores if s >= 100) / episodes * 100.0
    return {
        "mean_reward": float(np.mean(rewards)),
        "mean_score": float(np.mean(scores)),
        "max_score": int(np.max(scores)),
        "success_rate": success_rate,
        "mean_length": float(np.mean(lengths)),
    }


def train_dqn(env: FlappyUnityEnv, episodes: int = 500, seed: int = 42, save_prefix: str = "dqn_base"):
    os.makedirs("results", exist_ok=True)
    agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_dim, seed=seed)

    history = []
    best_score = -1

    for ep in range(1, episodes + 1):
        state = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.memory.push(state, action, reward, next_state, done)
            agent.train_step()

            state = next_state
            ep_reward += reward
            steps += 1

        agent.decay_epsilon()
        score = info["score"]
        history.append((ep, ep_reward, score, steps, agent.epsilon))

        if score > best_score:
            best_score = score
            agent.save(f"results/{save_prefix}_best.pth")

        if ep % 10 == 0 or score >= 100:
            print(
                f"Epizod {ep:4d}/{episodes} | Wynik: {score:3d} (Rekord: {best_score:3d}) | "
                f"Nagroda: {ep_reward:7.2f} | Kroki: {steps:4d} | Eps: {agent.epsilon:.3f}"
            )

    agent.save(f"results/{save_prefix}_final.pth")

    # Zapis historii do CSV
    csv_path = f"results/{save_prefix}_log.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "score", "steps", "epsilon"])
        writer.writerows(history)

    # Wykres procesu uczenia
    eps = [h[0] for h in history]
    rews = [h[1] for h in history]
    window = min(20, len(rews))
    moving_avg = np.convolve(rews, np.ones(window) / window, mode="valid")

    plt.figure(figsize=(10, 5))
    plt.plot(eps, rews, alpha=0.35, label="Zwrot w epizodzie")
    plt.plot(eps[window - 1 :], moving_avg, linewidth=2, label=f"Średnia krocząca ({window} ep.)")
    plt.title("Przebieg uczenia agenta DQN w środowisku Flappy Rabby")
    plt.xlabel("Numer epizodu")
    plt.ylabel("Skumulowana nagroda")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/{save_prefix}_learning_curve.png", dpi=150)
    plt.close()

    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flappy Rabby RL - Trening i ewaluacja")
    parser.add_argument("--mode", choices=["baseline", "train", "eval"], default="train")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--norm-rewards", action="store_true", help="Użyj przeskalowanych nagród (+1/+0.01/-1)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    env = FlappyUnityEnv(normalize_rewards=args.norm_rewards)
    try:
        if args.mode == "baseline":
            for name, bot in [("Losowy", RandomAgent(seed=args.seed)), ("Heurystyczny", HeuristicAgent())]:
                stats = evaluate_agent(env, bot, episodes=30)
                print(f"[Baseline - {name}] {stats}")
        elif args.mode == "train":
            train_dqn(env, episodes=args.episodes, seed=args.seed)
        elif args.mode == "eval":
            agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_dim)
            agent.load("results/dqn_base_best.pth")
            stats = evaluate_agent(env, agent, episodes=30, is_dqn=True)
            print(f"[DQN Eval] {stats}")
    finally:
        env.close()