import numpy as np
import gymnasium as gym
from gymnasium import spaces


class SingleJunctionEnv(gym.Env):
    """
    4 kollu tek kavşak ortamı.

    Gözlem (observation):
        [qN, qE, qS, qW, active_phase, phase_time]
        - qN, qE, qS, qW : Her yöndeki kuyruk uzunluğu (araç sayısı)
        - active_phase   : 0 = Kuzey-Güney yeşil, 1 = Doğu-Batı yeşil
        - phase_time     : Mevcut faz kaç saniyedir aktif

    Aksiyon (action):
        0 = Fazı koru
        1 = Uygunsa fazı değiştir (min_green sağlanıyorsa)

    Amaç:
        Toplam kuyruk uzunluğunu ve beklemeyi azaltmak.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        max_queue: int = 60,
        min_green: int = 10,
        poisson_lam=(0.6, 0.8, 0.6, 0.8),
        seed: int = 42,
    ):
        super().__init__()

        # -----------------------
        # Ortam parametreleri
        # -----------------------
        self.max_queue = max_queue      # Her yöndeki max kuyruk
        self.min_green = min_green      # Faz değiştirmeden önce minimum yeşil süre
        self.poisson_lam = np.array(poisson_lam, dtype=np.float32)  # geliş oranları
        self.rng = np.random.default_rng(seed)  # rastgele sayı üreticisi

        # -----------------------
        # Gözlem uzayı (state)
        # -----------------------
        # [qN, qE, qS, qW, active_phase, phase_time]
        high = np.array(
            [self.max_queue] * 4 + [1, 1000],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=0.0,
            high=high,
            shape=(6,),
            dtype=np.float32,
        )

        # -----------------------
        # Aksiyon uzayı (action)
        # -----------------------
        # 0: keep phase, 1: switch phase (if allowed)
        self.action_space = spaces.Discrete(2)

        # -----------------------
        # İç durum değişkenleri
        # -----------------------
        self.queues = None          # 4 elemanlı kuyruk dizisi
        self.active_phase = 0       # 0: NS, 1: EW
        self.phase_time = 0         # mevcut faz süresi
        self.t = 0                  # toplam adım sayısı

    # -------------------------------------------------
    # Ortamı sıfırlama (episode başlangıcı)
    # -------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # seed verilirse RNG güncellenir
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # 4 yönün kuyruklarını sıfırla
        self.queues = np.zeros(4, dtype=np.float32)

        # aktif faz = 0 (Kuzey–Güney yeşil başlıyoruz)
        self.active_phase = 0

        # mevcut fazın süresi 0
        self.phase_time = 0

        # toplam adım (time step)
        self.t = 0

        # gözlemi oluştur
        obs = self._obs()

        # Gymnasium standardına göre info dict döndürülür
        return obs, {}

    # -------------------------------------------------
    # Gözlem oluşturma
    # -------------------------------------------------
    def _obs(self):
        """
        Ortamın gözlemini (state) döndürür.
        Format:
        [qN, qE, qS, qW, active_phase, phase_time]
        """
        return np.array([
            self.queues[0],   # Kuzey
            self.queues[1],   # Doğu
            self.queues[2],   # Güney
            self.queues[3],   # Batı
            float(self.active_phase),
            float(self.phase_time)
        ], dtype=np.float32)

    # -------------------------------------------------
    # Bir adım ilerletme (step)
    # -------------------------------------------------
    def step(self, action: int):
        """
        Bir zaman adımı ilerlet:
        1) Araç gelişlerini simüle et (Poisson)
        2) Yeşil olan yönlerden araç çıkar (servis)
        3) Aksiyon ile faz değişimi kontrolü
        4) Ödülü hesapla
        """

        # 1) Araç gelişleri (Poisson)
        arrivals = self.rng.poisson(self.poisson_lam).astype(np.float32)
        self.queues = np.minimum(self.queues + arrivals, self.max_queue).astype(np.float32)

        # 2) Servis (yeşil fazdaki yönlerden araç çıkışı)
        # active_phase = 0  -> N ve S yeşil
        # active_phase = 1  -> E ve W yeşil
        if self.active_phase == 0:
            green_indices = [0, 2]  # N, S
        else:
            green_indices = [1, 3]  # E, W

        for i in green_indices:
            if self.queues[i] > 0:
                # Bu adımda 0,1 veya 2 araç geçsin (basit model)
                served = self.rng.integers(low=0, high=3)
                self.queues[i] = max(0.0, self.queues[i] - served)

        # 3) Aksiyon: fazı koru / değiştir
        # min_green sağlanmadan faz değiştirilmesine izin vermiyoruz
        if action == 1 and self.phase_time >= self.min_green:
            # Fazı değiştir
            self.active_phase = 1 - self.active_phase
            self.phase_time = 0
            # Çok sık faz değiştirmeyi caydırmak için hafif ceza
            switch_penalty = 2.0
        else:
            switch_penalty = 0.0

        # 4) Ödül: toplam kuyruk ne kadar azsa o kadar iyi
        waiting_cost = float(self.queues.sum())
        reward = -0.1 * waiting_cost - switch_penalty

        # Zamanı ilerlet
        self.phase_time += 1
        self.t += 1

        # Episode sonu koşulu (örnek: 1000 adım)
        terminated = self.t >= 1000
        truncated = False

        obs = self._obs()
        info = {
            "queues": self.queues.copy(),
            "active_phase": self.active_phase,
        }

        return obs, reward, terminated, truncated, info