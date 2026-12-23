"""Gymnasium environment for joint IRS phase-shift and resource allocation in 6G (Spec v2)."""
from collections.abc import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Configuration dictionary holding all fixed specification values for the 6G IRS network simulation (Spec v2)
CONFIG = {
    "grid_size": 50.0,
    "bs_pos": np.array([5.0, 5.0], dtype=np.float32),
    "irs_pos": np.array([25.0, 25.0], dtype=np.float32),
    "num_tiles": 16,
    "num_users": 3,
    "total_power_w": 20.0,          # Total transmit power in Watts
    "total_bandwidth_hz": 20e6,     # Total bandwidth in Hz (20 MHz)
    "noise_density_dbm_hz": -174.0, # Thermal noise spectral density in dBm/Hz
    "ref_gain_db": -65.0,           # Reference channel gain in dB
    "direct_pl_exponent": 2.2,      # Direct path path loss exponent
    "irs_amp_exponent": 1.1,        # IRS path amplitude exponent
    "rician_k": 10.0,               # Rician K-factor (linear)
    "direct_phase_per_m": 0.1,      # Direct phase change per meter
    "tile_phase_step": 0.5,         # Tile phase step per index
    "sinr_obs_min_db": -30.0,       # Minimum SINR observation clip in dB
    "sinr_obs_max_db": 100.0,       # Maximum SINR observation clip in dB
    "reward_throughput_norm_mbps": 100.0, # Normalization factor for throughput reward
    "max_episode_steps": 200,
    "seed": 42
}


# f(rng, num_users, step_count) -> demand per user, shape (num_users,), values in [0, 1]
DemandSource = Callable[[np.random.Generator, int, int], np.ndarray]


class SinusoidDemand:
    """Placeholder demand: a slow sinusoid per user with random phase plus small noise, clipped to [0.05, 1.0].

    Stand-in until the Telecom Italia Milan data is loaded in notebook 02. One step is one 10-minute
    slot, so the default period of 144 steps is one day. New phases are drawn whenever step_count is 0.
    """

    def __init__(self, period_steps: int = 144, mean: float = 0.5, amplitude: float = 0.4, noise_std: float = 0.03) -> None:
        """Store the shape of the daily demand curve."""
        self.period_steps = period_steps
        self.mean = mean
        self.amplitude = amplitude
        self.noise_std = noise_std
        self.phases = None

    def __call__(self, rng: np.random.Generator, num_users: int, step_count: int) -> np.ndarray:
        """Return the demand of every user for the given 10-minute slot."""
        if step_count == 0 or self.phases is None:
            self.phases = rng.uniform(0.0, 2.0 * np.pi, size=num_users)
        wave = np.sin(2.0 * np.pi * step_count / self.period_steps + self.phases)
        noise = rng.normal(0.0, self.noise_std, size=num_users)
        return np.clip(self.mean + self.amplitude * wave + noise, 0.05, 1.0)


class JointIRSResourceEnv(gym.Env):
    """Custom Gymnasium environment for joint IRS phase shift and resource allocation in 6G (Spec v2).

    With use_demand=True the observation also holds each user's demand, and the reward weights each
    user's rate by it. demand_source supplies the demand (default: SinusoidDemand) and is ignored
    when use_demand=False.
    """
    metadata = {"render_modes": []}

    def __init__(self, config: dict = CONFIG, use_demand: bool = False, demand_source: DemandSource | None = None) -> None:
        """Set up geometry constants and the observation and action spaces."""
        super().__init__()
        self.config = config
        self.num_users = config["num_users"]
        self.num_tiles = config["num_tiles"]
        self.use_demand = use_demand
        self.demand_source = SinusoidDemand() if use_demand and demand_source is None else demand_source
        self.demand = None

        # Geometric constants
        self.d_bi = np.linalg.norm(config["bs_pos"] - config["irs_pos"])
        self.g0 = 10.0 ** (config["ref_gain_db"] / 20.0)

        # Observation space: 13 continuous values (SINR clipped to [sinr_obs_min_db, sinr_obs_max_db])
        obs_low = np.array([0.0, 0.0, config["sinr_obs_min_db"], 0.0] * self.num_users + [0.0], dtype=np.float32)
        obs_high = np.array([config["grid_size"], config["grid_size"], config["sinr_obs_max_db"], 100.0] * self.num_users + [100.0], dtype=np.float32)
        if self.use_demand:
            # 3 more values: demand of each user in [0, 1]
            obs_low = np.append(obs_low, np.zeros(self.num_users, dtype=np.float32))
            obs_high = np.append(obs_high, np.ones(self.num_users, dtype=np.float32))
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        # Action space: 22 continuous values in [0, 1]
        # - 16 values: IRS phase shifts (scaled to [0, 2*pi))
        # - 3 values: Power fractions (normalized to sum to 1)
        # - 3 values: Bandwidth fractions (normalized to sum to 1)
        action_dim = self.num_tiles + self.num_users + self.num_users
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(action_dim,), dtype=np.float32)

        # Fading storage variables
        self.h_bi = None
        self.h_ri = None
        self.position_history = []

    def _draw_fading(self) -> tuple[np.ndarray, np.ndarray]:
        """Draw Rician fading for BS-IRS and IRS-user links (Spec v2)."""
        k_factor = self.config["rician_k"]
        los_w = np.sqrt(k_factor / (k_factor + 1.0))
        nlos_w = np.sqrt(1.0 / (k_factor + 1.0))

        # BS-IRS link (1xM vector)
        nlos_bi = (self.np_random.normal(0, 1, size=self.num_tiles) + 1j * self.np_random.normal(0, 1, size=self.num_tiles)) / np.sqrt(2)
        h_bi = los_w + nlos_w * nlos_bi

        # IRS-user link (KxM matrix)
        nlos_ri = (self.np_random.normal(0, 1, size=(self.num_users, self.num_tiles)) + 1j * self.np_random.normal(0, 1, size=(self.num_users, self.num_tiles))) / np.sqrt(2)
        h_ri = (los_w + nlos_w * nlos_ri)

        return h_bi, h_ri

    def _draw_demand(self) -> np.ndarray:
        """Get the demand for the current step from demand_source and validate it."""
        demand = np.asarray(self.demand_source(self._demand_rng, self.num_users, self.step_count), dtype=np.float64)
        if demand.shape != (self.num_users,):
            raise ValueError(f"demand_source must return shape ({self.num_users},), got {demand.shape}")
        if not ((demand >= 0.0) & (demand <= 1.0)).all():
            raise ValueError(f"demand_source must return values in [0, 1], got {demand}")
        return demand

    def _demand_weights(self) -> np.ndarray:
        """Return w_k = d_k / mean(d), or equal weights if every demand is zero."""
        mean_demand = np.mean(self.demand)
        return self.demand / mean_demand if mean_demand > 0.0 else np.ones(self.num_users)

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        """Reset the environment, randomizing user positions, fading, and resetting step counter."""
        gym.Env.reset(self, seed=seed)

        # Randomly initialize user positions within the grid
        self.user_positions = self.np_random.uniform(0.0, self.config["grid_size"], size=(self.num_users, 2)).astype(np.float32)
        # Initialize last SINR to -10 dB for all users
        self.user_sinrs = np.full(self.num_users, -10.0, dtype=np.float32)
        self.step_count = 0
        self.fading = None

        # Draw initial fading once for reset
        self.h_bi, self.h_ri = self._draw_fading()

        if self.use_demand:
            # Separate random stream: the same seed gives the same users and fading with or without demand
            self._demand_rng = self.np_random.spawn(1)[0]
            self.demand = self._draw_demand()

        self.position_history = [self.user_positions.copy()]
        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        """Construct the observation vector with clipped SINR (13 values, or 16 with demand)."""
        bs_pos = self.config["bs_pos"]
        irs_pos = self.config["irs_pos"]
        bs_irs_dist = np.linalg.norm(bs_pos - irs_pos)

        obs_list = []
        for k in range(self.num_users):
            x, y = self.user_positions[k]
            # Clip observation SINR to [sinr_obs_min_db, sinr_obs_max_db]
            sinr = np.clip(self.user_sinrs[k], self.config["sinr_obs_min_db"], self.config["sinr_obs_max_db"])
            dist_irs = np.linalg.norm(self.user_positions[k] - irs_pos)
            obs_list.extend([x, y, sinr, dist_irs])

        obs_list.append(bs_irs_dist)
        if self.use_demand:
            obs_list.extend(self.demand)
        return np.array(obs_list, dtype=np.float32)

    def _compute_sinr(self, irs_phases: np.ndarray, power_fractions: np.ndarray, bw_fractions: np.ndarray, fading: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
        """Vectorized SINR computation (Spec v2 override).

        If fading is None, the stored (self.h_bi, self.h_ri) are used; otherwise fading is an (h_bi, h_ri) tuple.
        """
        if fading is None:
            assert self.h_bi is not None, "call reset() before computing SINR"
            h_bi, h_ri = self.h_bi, self.h_ri
        else:
            h_bi, h_ri = fading
        bs_pos = self.config["bs_pos"]
        irs_pos = self.config["irs_pos"]

        # Path loss exponents
        direct_pl_exp = self.config["direct_pl_exponent"]
        pl_exp_irs = self.config["irs_amp_exponent"]

        # Distances
        d_bu = np.linalg.norm(bs_pos - self.user_positions, axis=1)
        d_ri = np.linalg.norm(irs_pos - self.user_positions, axis=1)
        d_bi = self.d_bi

        # 1. Complex direct path
        phase_d = self.config["direct_phase_per_m"] * d_bu
        # power exponent 2.2 -> amplitude exponent 1.1
        h_d = self.g0 * np.exp(1j * phase_d) / (np.maximum(d_bu, 1.0) ** (direct_pl_exp / 2.0))

        # 2. Complex IRS path (Vectorized)
        h_link = h_bi[None, :] * h_ri
        m_indices = np.arange(self.num_tiles)
        phi_geom = self.config["tile_phase_step"] * m_indices[None, :] + self.config["direct_phase_per_m"] * (d_bi + d_ri[:, None])
        phase_irs = np.angle(h_link) + phi_geom + irs_phases[None, :]

        irs_sum = np.sum(np.abs(h_link) * np.exp(1j * phase_irs), axis=1)
        h_irs = self.g0 * irs_sum / ( (d_bi ** pl_exp_irs) * (np.maximum(d_ri, 1.0) ** pl_exp_irs) )
        self._last_h_d = np.abs(h_d)
        self._last_h_irs = np.abs(h_irs)

        # 3. Total Channel
        h_total = h_d + h_irs

        # 4. SINR (orthogonal resources)
        user_powers = power_fractions * self.config["total_power_w"]
        user_bws = bw_fractions * self.config["total_bandwidth_hz"]
        noise_density_watts_hz = 10.0 ** ((self.config["noise_density_dbm_hz"] - 30.0) / 10.0)
        noise_power = noise_density_watts_hz * user_bws

        sinr_linear = (user_powers * (np.abs(h_total) ** 2)) / (noise_power + 1e-12)
        sinr_db = 10.0 * np.log10(np.maximum(sinr_linear, 1e-10))

        sinr_db = np.nan_to_num(sinr_db, nan=-100.0)
        return np.maximum(sinr_db, -100.0).astype(np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one environment step (Spec v2): draw fading once per step, compute SINR, rate, fairness, and reward."""
        assert self.h_bi is not None, 'call reset() first'
        action = np.clip(action, 0.0, 1.0)

        # 1. Parse actions: 16 IRS phases in [0, 2*pi), 3 power fractions, 3 bandwidth fractions
        irs_phases = action[:self.num_tiles] * 2.0 * np.pi

        raw_power = action[self.num_tiles : self.num_tiles + self.num_users]
        sum_power = np.sum(raw_power)
        power_frac = raw_power / (sum_power + 1e-8) if sum_power > 1e-8 else np.ones(self.num_users) / self.num_users

        raw_bw = action[self.num_tiles + self.num_users:]
        sum_bw = np.sum(raw_bw)
        bw_frac = raw_bw / (sum_bw + 1e-8) if sum_bw > 1e-8 else np.ones(self.num_users) / self.num_users

        # 2. Move users: random step in [-1, 1] on each axis, restricted inside [0, grid_size]
        delta = self.np_random.uniform(-1.0, 1.0, size=(self.num_users, 2)).astype(np.float32)
        self.user_positions += delta
        self.user_positions = np.clip(self.user_positions, 0.0, self.config["grid_size"])

        # 3. Draw fading ONCE per step and store
        self.h_bi, self.h_ri = self._draw_fading()

        # 4. Compute SINR in dB
        sinrs_db = self._compute_sinr(irs_phases, power_frac, bw_frac)
        self.user_sinrs = sinrs_db.copy()

        # 5. Compute per-user rate R_k = B_k * log2(1 + SINR_linear)
        sinr_linear = 10.0 ** (sinrs_db / 10.0)
        allocated_bws = bw_frac * self.config["total_bandwidth_hz"]
        rates_bps = allocated_bws * np.log2(1.0 + sinr_linear)

        total_throughput_bps = np.sum(rates_bps)
        throughput_mbps = total_throughput_bps / 1e6

        # 6. Jain's Fairness Index
        sum_rates = np.sum(rates_bps)
        sum_sq_rates = np.sum(rates_bps ** 2)
        fairness = (sum_rates ** 2) / (self.num_users * sum_sq_rates) if sum_sq_rates > 1e-12 else 1.0

        # 7. Reward = (total throughput in Mbps / 100) * Jain's Fairness Index (Spec v2)
        if self.use_demand:
            # Weight each rate by the demand the agent observed before choosing this action
            weights = self._demand_weights()
            reward = (np.sum(weights * rates_bps) / 1e6 / 100.0) * fairness
        else:
            reward = (throughput_mbps / 100.0) * fairness

        # 8. Step counter & termination / truncation
        self.step_count += 1
        truncated = self.step_count >= self.config["max_episode_steps"]
        terminated = False

        self.position_history.append(self.user_positions.copy())
        if len(self.position_history) > 31:
            self.position_history.pop(0)

        if self.use_demand:
            # Demand of the next 10-minute slot; it is observed now and weights the next reward
            reward_demand = self.demand
            self.demand = self._draw_demand()

        obs = self._get_obs()
        info = {
            "throughput_mbps": throughput_mbps,
            "fairness": fairness,
            "sinr_db": sinrs_db,
            "power_alloc": power_frac * self.config["total_power_w"],
            "bw_alloc": allocated_bws / 1e6,
            "rates_mbps": rates_bps / 1e6
        }
        if self.use_demand:
            # The values used in this step's reward
            info["demand"] = reward_demand
            info["weights"] = weights

        return obs, float(reward), terminated, truncated, info


def plot_layout(env: JointIRSResourceEnv) -> None:
    """Draw the 50x50 grid with BS, IRS, and the 3 users with their recent trajectories (needs matplotlib)."""
    import matplotlib.pyplot as plt  # imported here so training does not need matplotlib

    plt.figure(figsize=(8, 8))

    bs_pos = env.config["bs_pos"]
    irs_pos = env.config["irs_pos"]

    plt.scatter(bs_pos[0], bs_pos[1], marker='^', color='red', s=200, label='Base Station (5,5)', zorder=5)
    plt.scatter(irs_pos[0], irs_pos[1], marker='s', color='blue', s=200, label='IRS (25,25)', zorder=5)

    colors = ['green', 'purple', 'orange']
    for k in range(env.num_users):
        history_k = [p[k] for p in env.position_history]
        hx = [p[0] for p in history_k]
        hy = [p[1] for p in history_k]

        plt.plot(hx, hy, color=colors[k], linestyle='--', alpha=0.5, label=f'User {k+1} Trail')
        plt.scatter(hx[-1], hy[-1], marker='o', color=colors[k], s=100, label=f'User {k+1} (Current)', zorder=6)
        plt.text(hx[-1] + 1, hy[-1] + 1, f'U{k+1}', fontsize=12, fontweight='bold', color=colors[k])

    plt.xlim(0, env.config["grid_size"])
    plt.ylim(0, env.config["grid_size"])
    plt.xlabel("X Coordinate (m)")
    plt.ylabel("Y Coordinate (m)")
    plt.title("6G Network Layout (Spec v2): BS (^), IRS ([]), and User Trajectories")
    plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.0))
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.show()
