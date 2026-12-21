import argparse
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
import torch

from env import FlappyUnityEnv
from baseline_agent import RandomAgent, HeuristicAgent
from dqn_agent import DQNAgent

RESULTS_DIR = "results"
THRESHOLDS = (25, 50, 75, 100)


def run_prefix(run_name: str, seed: int) -> str:
    return f"{run_name}_seed{seed}"


def result_path(prefix: str, suffix: str) -> str:
    return os.path.join(RESULTS_DIR, f"{prefix}_{suffix}")


def ensure_writable(paths, overwrite: bool):
    existing = [path for path in paths if os.path.exists(path)]
    if existing and not overwrite:
        listed = "\n".join(f"  {path}" for path in existing)
        raise SystemExit(
            "Pliki tego przebiegu juz istnieja i nie zostana nadpisane:\n"
            f"{listed}\n"
            "Uzyj innej nazwy --run-name / innego --seed albo dodaj --overwrite."
        )


def threshold_rates(scores):
    n = max(len(scores), 1)
    return {f"rate_{t}": sum(1 for s in scores if s >= t) / n * 100.0 for t in THRESHOLDS}


def summarize_episodes(rewards, scores, lengths):
    stats = {
        "mean_reward": float(np.mean(rewards)),
        "mean_score": float(np.mean(scores)),
        "max_score": int(np.max(scores)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": threshold_rates(scores)["rate_100"],
    }
    stats.update(threshold_rates(scores))
    return stats


def evaluate_agent(env: FlappyUnityEnv, agent, episodes: int = 50, is_dqn: bool = False):
    rewards, scores, lengths = [], [], []
    episode_rows = []
    for ep in range(1, episodes + 1):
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
        episode_rows.append((ep, ep_reward, info["score"], steps))

    return summarize_episodes(rewards, scores, lengths), episode_rows


def write_csv(path: str, header, rows):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_eval_summary(path: str, rows):
    header = [
        "agent",
        "run_name",
        "seed",
        "episodes",
        "mean_reward",
        "mean_score",
        "max_score",
        "mean_length",
        "success_rate",
        "rate_25",
        "rate_50",
        "rate_75",
        "rate_100",
    ]
    write_csv(path, header, rows)


def summary_row(agent_name: str, run_name: str, seed: int, episodes: int, stats: dict):
    return [
        agent_name,
        run_name,
        seed,
        episodes,
        stats["mean_reward"],
        stats["mean_score"],
        stats["max_score"],
        stats["mean_length"],
        stats["success_rate"],
        stats["rate_25"],
        stats["rate_50"],
        stats["rate_75"],
        stats["rate_100"],
    ]


def save_checkpoint(path: str, payload: dict):
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def watch_agent(env: FlappyUnityEnv, agent, episodes: int = 0):
    ep = 0
    best_score = 0
    print("Podglad: Ctrl+C konczy ogladanie. Nic nie jest zapisywane do results/.")
    while episodes <= 0 or ep < episodes:
        ep += 1
        state = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0
        while not done:
            action = agent.select_action(state, eval_mode=True)
            state, reward, done, info = env.step(action)
            ep_reward += reward
            steps += 1
        score = info["score"]
        best_score = max(best_score, score)
        print(
            f"Watch epizod {ep:4d} | Wynik: {score:3d} (Najlepszy: {best_score:3d}) | "
            f"Nagroda: {ep_reward:7.2f} | Kroki: {steps:4d}"
        )


def plot_learning_curve(history, save_path: str, title_suffix: str):
    eps = [h[0] for h in history]
    rews = [h[1] for h in history]
    scores = [h[2] for h in history]
    window = min(20, len(rews))
    reward_avg = np.convolve(rews, np.ones(window) / window, mode="valid")
    score_avg = np.convolve(scores, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(eps, rews, alpha=0.35, label="Zwrot w epizodzie")
    axes[0].plot(eps[window - 1 :], reward_avg, linewidth=2, label=f"Srednia kroczaca ({window} ep.)")
    axes[0].set_ylabel("Skumulowana nagroda")
    axes[0].set_title(f"Przebieg uczenia DQN ({title_suffix})")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(eps, scores, alpha=0.35, label="Wynik w epizodzie")
    axes[1].plot(eps[window - 1 :], score_avg, linewidth=2, label=f"Srednia kroczaca ({window} ep.)")
    axes[1].set_xlabel("Numer epizodu")
    axes[1].set_ylabel("Wynik (liczba rur)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train_dqn(
    env: FlappyUnityEnv,
    episodes: int = 500,
    seed: int = 42,
    save_prefix: str = "dqn_base_seed42",
    run_name: str = "dqn_base",
    resume: bool = False,
    checkpoint_every: int = 10,
):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_dim, seed=seed)

    history = []
    best_score = -1
    start_episode = 1
    best_path = result_path(save_prefix, "best.pth")
    final_path = result_path(save_prefix, "final.pth")
    csv_path = result_path(save_prefix, "log.csv")
    plot_path = result_path(save_prefix, "learning_curve.png")
    checkpoint_path = result_path(save_prefix, "checkpoint.pt")

    if resume:
        payload = load_checkpoint(checkpoint_path)
        agent.load_training_state(payload["agent"])
        history = [tuple(row) for row in payload["history"]]
        best_score = int(payload["best_score"])
        start_episode = int(payload["episode"]) + 1
        print(
            f"Wznowiono trening od epizodu {start_episode}/{episodes} "
            f"(ostatni zapisany: {payload['episode']}, rekord: {best_score})"
        )
        if start_episode > episodes:
            print("Checkpoint obejmuje juz zadana liczbe epizodow. Nic do wznowienia.")
            return agent

    def write_progress_checkpoint(episode: int):
        save_checkpoint(
            checkpoint_path,
            {
                "episode": episode,
                "best_score": best_score,
                "history": history,
                "episodes_target": episodes,
                "seed": seed,
                "run_name": run_name,
                "agent": agent.export_training_state(),
            },
        )

    for ep in range(start_episode, episodes + 1):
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
            agent.save(best_path)

        if ep % checkpoint_every == 0 or ep == episodes:
            write_progress_checkpoint(ep)

        if ep % 10 == 0 or score >= 100:
            print(
                f"Epizod {ep:4d}/{episodes} | Wynik: {score:3d} (Rekord: {best_score:3d}) | "
                f"Nagroda: {ep_reward:7.2f} | Kroki: {steps:4d} | Eps: {agent.epsilon:.3f}"
            )

    agent.save(final_path)
    write_csv(csv_path, ["episode", "reward", "score", "steps", "epsilon"], history)
    plot_learning_curve(history, plot_path, f"{run_name}, seed={seed}")

    print(f"Zapisano model: {best_path}")
    print(f"Zapisano model: {final_path}")
    print(f"Zapisano log:   {csv_path}")
    print(f"Zapisano wykres:{plot_path}")
    print(f"Zapisano checkpoint: {checkpoint_path}")
    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flappy Rabby RL - Trening i ewaluacja")
    parser.add_argument("--mode", choices=["baseline", "train", "eval", "watch"], default="train")
    parser.add_argument("--episodes", type=int, default=300, help="Liczba epizodow treningu DQN")
    parser.add_argument("--eval-episodes", type=int, default=50, help="Liczba epizodow ewaluacji / baseline")
    parser.add_argument("--norm-rewards", action="store_true", help="Uzyj przeskalowanych nagrod (+1/+0.01/-1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="dqn_base", help="Nazwa przebiegu; pliki nie nadpisza dqn_base_*")
    parser.add_argument("--overwrite", action="store_true", help="Pozwol nadpisac pliki tego samego przebiegu i seeda")
    parser.add_argument("--resume", action="store_true", help="Wznow trening z ostatniego checkpointu")
    parser.add_argument("--checkpoint-every", type=int, default=10, help="Co ile epizodow zapisywac checkpoint")
    parser.add_argument("--watch-episodes", type=int, default=0, help="Liczba epizodow podgladu; 0 = az do Ctrl+C")
    args = parser.parse_args()

    prefix = run_prefix(args.run_name, args.seed)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.mode == "baseline":
        ensure_writable(
            [
                result_path(prefix, "baseline.csv"),
                result_path(prefix, "baseline_episodes.csv"),
            ],
            args.overwrite,
        )
    elif args.mode == "train":
        checkpoint_path = result_path(prefix, "checkpoint.pt")
        finished_paths = [
            result_path(prefix, "final.pth"),
            result_path(prefix, "log.csv"),
            result_path(prefix, "learning_curve.png"),
        ]
        if args.resume:
            if not os.path.exists(checkpoint_path):
                raise SystemExit(f"Brak checkpointu do wznowienia: {checkpoint_path}")
            if any(os.path.exists(path) for path in finished_paths) and not args.overwrite:
                raise SystemExit(
                    "Ten przebieg wyglada na zakonczony. Jesli chcesz trenowac od zera, dodaj --overwrite. "
                    "Do wznowienia niedokonczonego biegu nie uzywaj --overwrite."
                )
        else:
            if os.path.exists(checkpoint_path) and not args.overwrite:
                raise SystemExit(
                    f"Istnieje niedokonczony checkpoint: {checkpoint_path}\n"
                    "Wznow przez --resume albo zacznij od zera przez --overwrite."
                )
            ensure_writable(
                [
                    result_path(prefix, "best.pth"),
                    result_path(prefix, "final.pth"),
                    result_path(prefix, "log.csv"),
                    result_path(prefix, "learning_curve.png"),
                    checkpoint_path,
                ],
                args.overwrite,
            )
    elif args.mode == "eval":
        model_path = result_path(prefix, "best.pth")
        if not os.path.exists(model_path):
            raise SystemExit(f"Brak modelu do ewaluacji: {model_path}")
        ensure_writable(
            [
                result_path(prefix, "eval.csv"),
                result_path(prefix, "eval_episodes.csv"),
            ],
            args.overwrite,
        )
    elif args.mode == "watch":
        model_path = result_path(prefix, "best.pth")
        if not os.path.exists(model_path):
            raise SystemExit(f"Brak modelu do podgladu: {model_path}")

    env = FlappyUnityEnv(normalize_rewards=args.norm_rewards)
    try:
        if args.mode == "baseline":
            summary_rows = []
            episode_rows = []
            for name, bot in [("RandomAgent", RandomAgent(seed=args.seed)), ("HeuristicAgent", HeuristicAgent())]:
                stats, rows = evaluate_agent(env, bot, episodes=args.eval_episodes)
                print(f"[Baseline - {name}] {stats}")
                summary_rows.append(summary_row(name, args.run_name, args.seed, args.eval_episodes, stats))
                for ep, reward, score, steps in rows:
                    episode_rows.append((name, args.seed, ep, reward, score, steps))

            summary_path = result_path(prefix, "baseline.csv")
            episodes_path = result_path(prefix, "baseline_episodes.csv")
            save_eval_summary(summary_path, summary_rows)
            write_csv(
                episodes_path,
                ["agent", "seed", "episode", "reward", "score", "steps"],
                episode_rows,
            )
            print(f"Zapisano baseline: {summary_path}")
            print(f"Zapisano epizody:  {episodes_path}")
        elif args.mode == "train":
            train_dqn(
                env,
                episodes=args.episodes,
                seed=args.seed,
                save_prefix=prefix,
                run_name=args.run_name,
                resume=args.resume,
                checkpoint_every=args.checkpoint_every,
            )
        elif args.mode == "eval":
            agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_dim, seed=args.seed)
            model_path = result_path(prefix, "best.pth")
            agent.load(model_path)
            stats, rows = evaluate_agent(env, agent, episodes=args.eval_episodes, is_dqn=True)
            print(f"[DQN Eval] {stats}")

            summary_path = result_path(prefix, "eval.csv")
            episodes_path = result_path(prefix, "eval_episodes.csv")
            save_eval_summary(
                summary_path,
                [summary_row("DQN", args.run_name, args.seed, args.eval_episodes, stats)],
            )
            write_csv(
                episodes_path,
                ["episode", "reward", "score", "steps"],
                rows,
            )
            print(f"Zapisano ewaluacje: {summary_path}")
            print(f"Zapisano epizody:   {episodes_path}")
            print(f"Wczytano model:     {model_path}")
        elif args.mode == "watch":
            agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_dim, seed=args.seed)
            model_path = result_path(prefix, "best.pth")
            agent.load(model_path)
            print(f"Wczytano model: {model_path}")
            try:
                watch_agent(env, agent, episodes=args.watch_episodes)
            except KeyboardInterrupt:
                print("\nPodglad zatrzymany.")
    finally:
        env.close()
