"""Compare the existing PPO checkpoint against a fixed-time baseline."""
import csv
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from evaluate import roll_out_agent, roll_out_fixed

def main():
    model = PPO.load("results/ppo_traffic.zip")
    rows = []
    for seed in range(2024, 2034):
        for label, run in [("PPO", lambda: roll_out_agent(model, steps=1000, seed=seed)),
                           ("Fixed", lambda: roll_out_fixed(steps=1000, seed=seed))]:
            rewards, queues, _ = run()
            rows.append({"seed": seed, "policy": label, "mean_queue": float(np.mean(queues)),
                         "total_reward": float(np.sum(rewards))})
    path = Path("results/benchmark_latest.csv")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for label in ("PPO", "Fixed"):
        scores = [row["mean_queue"] for row in rows if row["policy"] == label]
        print(f"{label}: mean queue {np.mean(scores):.3f} +/- {np.std(scores, ddof=1):.3f}")
if __name__ == "__main__":
    main()
