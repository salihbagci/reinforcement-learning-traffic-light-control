import os
import time

import numpy as np
import pandas as pd
import streamlit as st

from stable_baselines3 import PPO
from env import SingleJunctionEnv

RESULTS_DIR = "results"


# =====================================================
# 1) Faz Görselleştirme Fonksiyonu
# =====================================================
def draw_phase_view(active_phase: int):
    """
    active_phase:
        0 -> Kuzey-Güney yeşil, Doğu-Batı kırmızı
        1 -> Doğu-Batı yeşil, Kuzey-Güney kırmızı
    Basit kavşak şeması.
    """
    if active_phase == 0:
        ns_text = "🟢 Kuzey-Güney (NS) YEŞİL"
        ew_text = "🔴 Doğu-Batı (EW) KIRMIZI"
    else:
        ns_text = "🔴 Kuzey-Güney (NS) KIRMIZI"
        ew_text = "🟢 Doğu-Batı (EW) YEŞİL"

    st.markdown(
        f"""
        <div style="text-align:center; font-size:18px; margin-top:10px;">
            <div style="margin-bottom:8px;">{ns_text}</div>
            <div style="font-size:28px; margin-bottom:4px;">⬆️ ⬇️</div>
            <div style="margin-bottom:8px;">{ew_text}</div>
            <div style="font-size:28px;">⬅️ ➡️</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 2) PPO Modelini Yükleme
# =====================================================
def load_model():
    model_path = os.path.join(RESULTS_DIR, "ppo_traffic.zip")
    if not os.path.exists(model_path):
        st.error("Model bulunamadı. Önce terminalde `python train.py` çalıştırmalısın.")
        return None
    model = PPO.load(model_path)
    return model


# =====================================================
# 3) Fixed-Time Politika
# =====================================================
def fixed_time_policy(phase: int, phase_time: int, min_green: int = 20) -> int:
    """
    Sabit zamanlı politika:
      - Her faz min_green adım yeşil kalır.
      - Sonra faz değiştir (1)
    """
    if phase_time >= min_green:
        return 1  # faz değiştir
    return 0      # fazı koru


# =====================================================
# 4) Simülasyon Çalıştırma
# =====================================================
def run_episode(policy: str, steps: int, seed: int, min_green_fixed: int = 20):
    env = SingleJunctionEnv(seed=seed)
    obs, _ = env.reset()

    # PPO ajanı gerekiyorsa yükle
    model = None
    if policy == "PPO Ajanı":
        model = load_model()
        if model is None:
            return None

    records = []

    for t in range(steps):
        qN, qE, qS, qW, active_phase, phase_time = obs

        if policy == "PPO Ajanı":
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
        else:
            action = fixed_time_policy(int(active_phase), int(phase_time), min_green=min_green_fixed)

        obs, reward, terminated, truncated, info = env.step(action)

        total_queue = float(info["queues"].sum())

        records.append(
            {
                "step": t,
                "qN": info["queues"][0],
                "qE": info["queues"][1],
                "qS": info["queues"][2],
                "qW": info["queues"][3],
                "total_queue": total_queue,
                "active_phase": info["active_phase"],
                "reward": reward,
            }
        )

        if terminated or truncated:
            break

    df = pd.DataFrame(records)
    return df


# =====================================================
# 5) STREAMLIT ARAYÜZÜ
# =====================================================

st.set_page_config(page_title="Trafik Işığı RL Demo", layout="wide")

st.title("🚦 Pekiştirmeli Öğrenme ile Trafik Işığı Kontrolü")

st.write(
    """
Bu arayüzde, tek kavşaklı trafik ortamında:

- **PPO ajanı** ile öğrenilmiş politikayı  
- **Sabit zamanlı (Fixed-Time)** politikayı  

karşılaştırmalı olarak gözlemleyebilirsin.
"""
)

# -----------------------------------------------------
# Sidebar – Ayarlar
# -----------------------------------------------------
with st.sidebar:
    st.header("Simülasyon Ayarları")
    policy = st.selectbox("Politika seç:", ["PPO Ajanı", "Fixed-Time"])
    steps = st.slider("Adım sayısı", min_value=100, max_value=2000, value=1000, step=100)
    seed = st.number_input("Rastgele seed", min_value=0, max_value=9999, value=2024, step=1)
    min_green_fixed = st.slider(
        "Fixed-Time için minimum yeşil süre (adım)",
        min_value=5, max_value=60, value=20, step=5
    )

    run_button = st.button("Simülasyonu Çalıştır")
    anim_button = st.button("▶ Adım Adım Animasyonu Başlat")


# -----------------------------------------------------
# Simülasyon Çalıştırma veya Session State'ten Alma
# -----------------------------------------------------
if "last_df" not in st.session_state:
    st.session_state["last_df"] = None
    st.session_state["last_policy"] = None

if run_button:
    st.info("Simülasyon çalıştırılıyor...")
    df = run_episode(policy, steps, seed, min_green_fixed)
    if df is not None and not df.empty:
        st.session_state["last_df"] = df
        st.session_state["last_policy"] = policy
        st.success("Simülasyon tamamlandı.")
    else:
        st.error("Simülasyon sonucu boş döndü. Model eğitimli mi, kontrol et (`python train.py`).")

df = st.session_state["last_df"]

# Eğer elimizde bir simülasyon sonucu varsa, arayüzü göster
if df is not None and not df.empty:
    col1, col2 = st.columns(2)

    # ----------------------------------------
    # Solda grafikler
    # ----------------------------------------
    with col1:
        st.subheader("Toplam Kuyruk Uzunluğu (Zaman Serisi)")
        st.line_chart(df.set_index("step")["total_queue"])

        st.subheader("Yön Bazlı Kuyruklar")
        st.line_chart(df.set_index("step")[["qN", "qE", "qS", "qW"]])

    # ----------------------------------------
    # Sağda istatistik + faz gösterimi + animasyon
    # ----------------------------------------
    with col2:
        st.subheader("Temel İstatistikler")
        st.write(f"🔢 Toplam adım: **{len(df)}**")
        st.write(f"🚗 Ortalama toplam kuyruk: **{df['total_queue'].mean():.2f} araç**")
        st.write(f"🏆 Adım başına ortalama ödül: **{df['reward'].mean():.2f}**")

        st.subheader("Faz Görselleştirme (Işık Durumu)")

        # Statik inceleme için adım seç
        step_idx = st.slider(
            "Fazı görmek için adım seç:",
            min_value=0,
            max_value=len(df) - 1,
            value=len(df) - 1,
        )

        active_phase_at_step = int(df.iloc[step_idx]["active_phase"])
        st.write(f"Seçilen adım: **{step_idx}** | active_phase: **{active_phase_at_step}**")
        draw_phase_view(active_phase_at_step)

        st.subheader("Veri Tablosu (ilk 20 satır)")
        st.dataframe(df.head(20))

        # -----------------------------
        # Adım Adım Animasyon
        # -----------------------------
        st.subheader("Adım Adım Animasyon")

        anim_phase_placeholder = st.empty()
        anim_metric_placeholder = st.empty()

        if anim_button:
            st.info("Animasyon oynatılıyor...")
            for i in range(len(df)):
                row = df.iloc[i]
                with anim_phase_placeholder:
                    st.write(f"Adım: **{i}** | Faz: **{int(row['active_phase'])}**")
                    draw_phase_view(int(row["active_phase"]))
                with anim_metric_placeholder:
                    st.write(
                        f"Toplam kuyruk: **{row['total_queue']:.0f} araç** | "
                        f"Adım ödülü: **{row['reward']:.2f}**"
                    )
                time.sleep(0.1)
            st.success("Animasyon bitti.")

else:
    st.info("Önce sol taraftan ayarları seçip **Simülasyonu Çalıştır** butonuna basmalısın.")