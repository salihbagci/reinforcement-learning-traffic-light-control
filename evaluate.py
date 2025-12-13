import os
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from env import SingleJunctionEnv

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def fixed_time_policy(phase: int, phase_time: int, min_green: int = 20) -> int:
    """
    Çok basit sabit zamanlı politika:
    - Her faz en az 'min_green' adım yeşil kalıyor.
    - Süre dolunca faz değişim aksiyonu gönderiyor.

    Aksiyonlar:
        0 -> Fazı koru
        1 -> Fazı değiştir (env min_green şartını ayrıca kontrol ediyor)
    """
    if phase_time >= min_green:
        return 1  # geçiş iste
    return 0      # aynı fazda kal


def roll_out_agent(model, steps: int = 3000, seed: int = 2024):
    """
    Eğitilmiş PPO ajanını ortamda koştur.
    Geri dönenler:
        rewards : adım başı ödül
        queues  : her adım toplam kuyruk uzunluğu
        phases  : aktif faz (0/1)
    """
    env = SingleJunctionEnv(seed=seed)
    obs, _ = env.reset()

    rewards = []
    queues = []
    phases = []

    for t in range(steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, terminated, truncated, info = env.step(int(action))

        rewards.append(r)
        queues.append(info["queues"].sum())
        phases.append(info["active_phase"])

        if terminated or truncated:
            break

    return np.array(rewards), np.array(queues), np.array(phases)


def roll_out_fixed(steps: int = 3000, seed: int = 2024):
    """
    Sabit zamanlı (fixed-time) trafik ışığı politikası ile ortamı koştur.
    Aynı metrikleri döner.
    """
    env = SingleJunctionEnv(seed=seed)
    obs, _ = env.reset()

    rewards = []
    queues = []
    phases = []

    for t in range(steps):
        # obs = [qN, qE, qS, qW, active_phase, phase_time]
        active_phase = int(obs[4])
        phase_time = int(obs[5])

        action = fixed_time_policy(active_phase, phase_time, min_green=20)
        obs, r, terminated, truncated, info = env.step(int(action))

        rewards.append(r)
        queues.append(info["queues"].sum())
        phases.append(info["active_phase"])

        if terminated or truncated:
            break

    return np.array(rewards), np.array(queues), np.array(phases)


def main():
    # 1) Modeli yükle
    model_path = os.path.join(RESULTS_DIR, "ppo_traffic.zip")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model bulunamadı: {model_path}  (Önce python train.py çalıştırmalısın.)"
        )

    model = PPO.load(model_path)

    # 2) Ajan ve fixed-time için rollout
    a_rewards, a_queues, a_phases = roll_out_agent(model, steps=3000, seed=2024)
    f_rewards, f_queues, f_phases = roll_out_fixed(steps=3000, seed=2024)

    # 3) Grafikler

    # 3.1 Ajan için kümülatif ödül grafiği
    plt.figure()
    plt.plot(np.cumsum(a_rewards))
    plt.title("PPO Ajanı - Kümülatif Ödül")
    plt.xlabel("Adım")
    plt.ylabel("Kümülatif Ödül")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "eval_agent_cumreward.png"))
    plt.close()

    # 3.2 Toplam kuyruk karşılaştırması (zaman serisi)
    plt.figure()
    plt.plot(a_queues, label="PPO Ajanı")
    plt.plot(f_queues, label="Fixed-Time", alpha=0.7)
    plt.title("Toplam Kuyruk Uzunluğu (Zamana Göre)")
    plt.xlabel("Adım")
    plt.ylabel("Toplam Kuyruk (araç)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "eval_queues_compare.png"))
    plt.close()

    # 3.3 Ortalama kuyruk bar grafiği
    agent_avg_q = float(np.mean(a_queues))
    fixed_avg_q = float(np.mean(f_queues))

    plt.figure()
    plt.bar(["PPO Ajanı", "Fixed-Time"], [agent_avg_q, fixed_avg_q])
    plt.title("Ortalama Toplam Kuyruk (Daha Düşük = Daha İyi)")
    plt.ylabel("Ortalama Kuyruk")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "eval_queues_bar.png"))
    plt.close()

    # 4) Konsola kısa özet yaz
    print("=== Değerlendirme Özeti ===")
    print(f"Ajan - adım başı ortalama ödül:   {np.mean(a_rewards):.3f}")
    print(f"Fixed - adım başı ortalama ödül:  {np.mean(f_rewards):.3f}")
    print(f"Ajan - ort. toplam kuyruk:        {agent_avg_q:.3f}")
    print(f"Fixed - ort. toplam kuyruk:       {fixed_avg_q:.3f}")
    print("Grafikler results/ klasörüne kaydedildi.")


if __name__ == "__main__":
    main()