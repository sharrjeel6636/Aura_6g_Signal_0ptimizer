"""Baseline policies and the evaluation loop for JointIRSResourceEnv (13-value observation, no demand).

A policy factory make_policy(seed) returns policy(obs) -> action, a float32 array of 22 values in [0, 1]:
16 IRS phases, 3 power weights, 3 bandwidth weights. Use a fresh policy, with seed = episode seed, for
every episode, so results are reproducible and do not depend on the order of evaluation.
"""
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.irs_env import CONFIG, JointIRSResourceEnv

Policy = Callable[[np.ndarray], np.ndarray]
PolicyFactory = Callable[[int], Policy]

NUM_TILES = CONFIG["num_tiles"]
NUM_USERS = CONFIG["num_users"]
ACTION_DIM = NUM_TILES + 2 * NUM_USERS
GREEDY_SHARE = 0.7  # share of power and bandwidth for the favoured user

METRIC_COLUMNS = ["seed", "throughput_mbps", "fairness", "sinr_db", "reward", "episode_return"]


def _last_sinrs(obs: np.ndarray) -> np.ndarray:
    """Return each user's last SINR in dB (third value of each user's block of 4)."""
    return obs[2 : 4 * NUM_USERS : 4]


def random_factory(seed: int) -> Policy:
    """Random baseline: every step draws a new uniform action in [0, 1]^22."""
    rng = np.random.default_rng(seed)
    return lambda obs: rng.random(ACTION_DIM, dtype=np.float32)


def equal_split_factory(seed: int) -> Policy:
    """Equal-split baseline: 1/3 of power and bandwidth each, new random IRS phases at every step."""
    rng = np.random.default_rng(seed)

    def policy(obs: np.ndarray) -> np.ndarray:
        action = np.ones(ACTION_DIM, dtype=np.float32)  # equal weights normalise to 1/3 each inside the env
        action[:NUM_TILES] = rng.random(NUM_TILES, dtype=np.float32)  # IRS phases are not optimized
        return action

    return policy


def equal_split_zero_factory(seed: int) -> Policy:
    """Equal-split with all IRS phases at 0 (the seed is unused because nothing is random)."""
    action = np.ones(ACTION_DIM, dtype=np.float32)
    action[:NUM_TILES] = 0.0
    return lambda obs: action.copy()


def greedy_factory(seed: int) -> Policy:
    """Greedy baseline: 70% of power and bandwidth to the user with the highest last SINR, 15% to each other user."""
    rng = np.random.default_rng(seed)

    def policy(obs: np.ndarray) -> np.ndarray:
        # Greedy: it pushes resources to the user that already has the best channel (highest last SINR).
        # This raises raw throughput but ignores fairness, so the other two users are starved.
        weights = np.full(NUM_USERS, (1.0 - GREEDY_SHARE) / (NUM_USERS - 1), dtype=np.float32)
        weights[np.argmax(_last_sinrs(obs))] = GREEDY_SHARE
        phases = rng.random(NUM_TILES, dtype=np.float32)  # IRS phases are not optimized
        return np.concatenate([phases, weights, weights])  # phases, power, bandwidth

    return policy


def geometry_heuristic_factory(seed: int) -> Policy:
    """Extra reference: aim the IRS at the weakest user using only the observation and the known layout constants.

    The seed is unused because nothing is random.
    """
    tile_index = np.arange(NUM_TILES)

    def policy(obs: np.ndarray) -> np.ndarray:
        t = int(np.argmin(_last_sinrs(obs)))  # weakest user: lowest last SINR
        user_pos = obs[4 * t : 4 * t + 2]
        d_bu = np.linalg.norm(user_pos - CONFIG["bs_pos"])
        d_ri = np.linalg.norm(user_pos - CONFIG["irs_pos"])
        d_bi = obs[4 * NUM_USERS]

        # This cancels the known geometric phase so that the IRS path adds to the direct path.
        # The random fading phase is not known to the agent, but the Rician K=10 makes it small.
        phi_geom = CONFIG["tile_phase_step"] * tile_index + CONFIG["direct_phase_per_m"] * (d_bi + d_ri)
        phases = (CONFIG["direct_phase_per_m"] * d_bu - phi_geom) % (2 * np.pi)

        action = np.ones(ACTION_DIM, dtype=np.float32)  # equal power and bandwidth weights
        action[:NUM_TILES] = phases / (2 * np.pi)  # the env scales [0, 1] back to [0, 2*pi]
        return action

    return policy


# The three baselines required by the project documents
BASELINES: dict[str, PolicyFactory] = {
    "Random": random_factory,
    "Equal-split": equal_split_factory,
    "Greedy": greedy_factory,
}

# Extra references, not part of the documents
EXTRA_BASELINES: dict[str, PolicyFactory] = {
    "Equal-split (zero phases)": equal_split_zero_factory,
    "Geometry heuristic (extra)": geometry_heuristic_factory,
}


def evaluate_policy(env: JointIRSResourceEnv, make_policy: PolicyFactory, n_episodes: int, seed_start: int) -> pd.DataFrame:
    """Run one fresh policy per episode (seeds seed_start, seed_start + 1, ...) and return one row of metrics each.

    All metrics are means over the steps of the episode, except episode_return, which is the sum of rewards.
    """
    ep_steps = env.config["max_episode_steps"]
    rows = []
    for seed in range(seed_start, seed_start + n_episodes):
        obs, _ = env.reset(seed=seed)
        policy = make_policy(seed)
        throughputs, fairnesses, sinrs, rewards = [], [], [], []

        truncated = False
        while not truncated:
            action = policy(obs)
            # The env clips silently, so a badly scaled action would otherwise go unnoticed
            assert action.shape == (ACTION_DIM,) and action.dtype == np.float32, "action must be float32, shape (22,)"
            assert np.all((action >= 0.0) & (action <= 1.0)), "action values must be in [0, 1]"

            obs, reward, terminated, truncated, info = env.step(action)
            assert not terminated, "this env must never terminate"
            throughputs.append(info["throughput_mbps"])
            fairnesses.append(info["fairness"])
            sinrs.append(np.mean(info["sinr_db"]))  # mean over the users
            rewards.append(reward)
            assert len(rewards) <= ep_steps, "episode ran past max_episode_steps"

        assert len(rewards) == ep_steps, f"episode ended after {len(rewards)} steps"
        rows.append([seed, np.mean(throughputs), np.mean(fairnesses), np.mean(sinrs), np.mean(rewards), np.sum(rewards)])

    results = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    assert np.isfinite(results.to_numpy()).all(), "found NaN or inf in the results"
    return results
