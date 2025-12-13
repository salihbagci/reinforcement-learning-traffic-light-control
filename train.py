import os
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from env import SingleJunctionEnv

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def make_env(seed=42):
    """
    Her bir süreç için ayrı bir SingleJunctionEnv oluşturur.
    Monitor ile sarıp episode ödüllerini/uzunluklarını loglarız.
    """
    def _init():
        env = SingleJunctionEnv(seed=seed)
        env = Monitor(env)  # episode reward, length kaydı
        return env
    return _init


def main():
    # 4 paralel ortam ile daha stabil ve hızlı öğrenme
    venv = DummyVecEnv([make_env(42 + i) for i in range(4)])
    venv = VecMonitor(venv)

    # PPO ajanı
    model = PPO(
        "MlpPolicy",
        venv,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        gamma=0.99,
        gae_lambda=0.95,
        n_epochs=10,
        clip_range=0.2,
        seed=42,
    )

    total_ts = 200_000
    print(f"Training PPO for {total_ts} timesteps...")
    model.learn(total_timesteps=total_ts, progress_bar=False)

    # Modeli kaydet
    model_path = os.path.join(RESULTS_DIR, "ppo_traffic")
    model.save(model_path)
    print(f"Model saved to {model_path}.zip")

    # Tek bir ortamda kısa bir değerlendirme episode'u
    env = SingleJunctionEnv(seed=123)
    obs, _ = env.reset()
    rewards = []
    queues = []

    for t in range(3000):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, terminated, truncated, info = env.step(int(action))
        rewards.append(r)
        queues.append(info["queues"].sum())
        if terminated or truncated:
            break

    # Kümülatif ödül grafiği
    cum_rewards = np.cumsum(rewards)
    plt.figure()
    plt.plot(cum_rewards)
    plt.title("Sample Eval Episode - Cumulative Reward")
    plt.xlabel("Step")
    plt.ylabel("Cumulative Reward")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_rewards.png"))
    plt.close()

    # Kuyruk uzunluğu grafiği (bonus)
    plt.figure()
    plt.plot(queues)
    plt.title("Sample Eval Episode - Total Queue Length")
    plt.xlabel("Step")
    plt.ylabel("Total Queue")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_queues.png"))
    plt.close()

    print("Evaluation plots saved under results/ directory.")


if __name__ == "__main__":
    main()