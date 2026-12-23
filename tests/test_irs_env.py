"""Acceptance tests for JointIRSResourceEnv (Spec v2)."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.irs_env import CONFIG, JointIRSResourceEnv

NUM_EPISODES = 20
EP_STEPS = 200


def oracle_phases(env, h_link):
    """Phases that align every IRS tile with the direct path of user 0."""
    cfg = env.config
    d_bu_0 = np.linalg.norm(cfg["bs_pos"] - env.user_positions[0])
    d_ri_0 = np.linalg.norm(cfg["irs_pos"] - env.user_positions[0])
    phi_geom = cfg["tile_phase_step"] * np.arange(env.num_tiles) + cfg["direct_phase_per_m"] * (env.d_bi + d_ri_0)
    return (cfg["direct_phase_per_m"] * d_bu_0 - np.angle(h_link) - phi_geom) % (2.0 * np.pi)


def random_policy(env, rng):
    """Uniform random action."""
    return rng.random(env.action_space.shape[0], dtype=np.float32)


def oracle_like_policy(env, rng):
    """Oracle phases from the pre-step state, with equal power and bandwidth."""
    phases = oracle_phases(env, env.h_bi * env.h_ri[0])
    return np.concatenate([phases / (2.0 * np.pi), np.ones(2 * env.num_users)]).astype(np.float32)


@pytest.fixture(scope="module")
def rollouts():
    """Run both policies once and share the recorded results between tests."""
    env = JointIRSResourceEnv(CONFIG)
    rng = np.random.default_rng(0)
    data = {"obs": [], "inside": [], "rewards": [], "terminated": [], "truncated": []}
    for policy in (random_policy, oracle_like_policy):
        for ep in range(NUM_EPISODES):
            obs, _ = env.reset(seed=ep)
            data["obs"].append(obs)
            data["inside"].append(env.observation_space.contains(obs))
            for _ in range(EP_STEPS):
                obs, reward, terminated, truncated, _ = env.step(policy(env, rng))
                data["obs"].append(obs)
                data["inside"].append(env.observation_space.contains(obs))
                data["rewards"].append(reward)
                data["terminated"].append(terminated)
                data["truncated"].append(truncated)
    return {key: np.array(values) for key, values in data.items()}


def test_reset_reproducible():
    """Same seed and same actions give the same trajectory."""
    env_a, env_b = JointIRSResourceEnv(CONFIG), JointIRSResourceEnv(CONFIG)
    assert np.allclose(env_a.reset(seed=123)[0], env_b.reset(seed=123)[0])
    for action in np.random.default_rng(7).random((50, env_a.action_space.shape[0]), dtype=np.float32):
        obs_a, rew_a, *_ = env_a.step(action)
        obs_b, rew_b, *_ = env_b.step(action)
        assert np.allclose(obs_a, obs_b)
        assert np.allclose(rew_a, rew_b)


def test_obs_inside_space(rollouts):
    """Observations are finite and inside the space, and the Gymnasium API check passes."""
    assert len(rollouts["inside"]) == 2 * NUM_EPISODES * (EP_STEPS + 1)
    assert np.isfinite(rollouts["obs"]).all()
    assert rollouts["inside"].all()
    check_env(JointIRSResourceEnv(CONFIG), skip_render_check=True)


def test_oracle_beats_random():
    """Oracle phases beat random phases; all-zero phases do not."""
    env = JointIRSResourceEnv(CONFIG)
    env.reset(seed=42)
    fading = env._draw_fading()
    h_link = fading[0] * fading[1][0]
    equal = np.ones(env.num_users) / env.num_users
    sinr = []
    for _ in range(2000):
        env.user_positions[0] = env.np_random.uniform(0.0, CONFIG["grid_size"], size=2)
        phase_sets = (
            env.np_random.uniform(0.0, 2.0 * np.pi, size=env.num_tiles),
            np.zeros(env.num_tiles),
            oracle_phases(env, h_link),
        )
        sinr.append([env._compute_sinr(p, equal, equal, fading)[0] for p in phase_sets])
    rand, zero, oracle = np.array(sinr).T
    assert oracle.mean() > rand.mean() + 3.0
    assert np.mean(oracle > rand) > 0.99
    assert abs(zero.mean() - rand.mean()) < 2.0


def test_reward_finite(rollouts):
    """Rewards are finite and in [0, 5], including for degenerate actions."""
    rewards = rollouts["rewards"]
    assert np.isfinite(rewards).all()
    assert ((rewards >= 0.0) & (rewards <= 5.0)).all()

    env = JointIRSResourceEnv(CONFIG)
    env.reset(seed=0)
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    obs, reward, _, _, info = env.step(action)
    assert np.isfinite(obs).all() and np.isfinite(reward)
    assert all(np.isfinite(v).all() for v in info.values())
    assert np.allclose(info["power_alloc"], CONFIG["total_power_w"] / env.num_users)
    assert np.allclose(info["bw_alloc"], CONFIG["total_bandwidth_hz"] / 1e6 / env.num_users)

    action[env.num_tiles] = 1.0  # power part = [1, 0, 0]
    obs, reward, _, _, info = env.step(action)
    assert np.isfinite(obs).all() and np.isfinite(reward)
    assert np.isclose(info["power_alloc"].sum(), CONFIG["total_power_w"], rtol=1e-4)


def test_truncation_at_200(rollouts):
    """Every episode is truncated exactly at step 200 and never terminates."""
    truncated = rollouts["truncated"].reshape(2 * NUM_EPISODES, EP_STEPS)
    assert truncated[:, -1].all()
    assert not truncated[:, :-1].any()
    assert not rollouts["terminated"].any()


def test_default_obs_shape():
    """Without demand the observation keeps its 13 values and info has no demand entries."""
    env = JointIRSResourceEnv(CONFIG)
    assert env.observation_space.shape == (13,)
    assert env.reset(seed=0)[0].shape == (13,)
    obs, _, _, _, info = env.step(np.full(env.action_space.shape, 0.5, dtype=np.float32))
    assert obs.shape == (13,)
    assert "demand" not in info and "weights" not in info


def test_demand_obs_inside_space():
    """With demand the observation has 16 values and stays inside the space over 20 episodes."""
    env = JointIRSResourceEnv(CONFIG, use_demand=True)
    rng = np.random.default_rng(0)
    assert env.observation_space.shape == (16,)
    for ep in range(NUM_EPISODES):
        obs, _ = env.reset(seed=ep)
        assert obs.shape == (16,) and env.observation_space.contains(obs)
        for _ in range(EP_STEPS):
            previous_demand = obs[13:]
            obs, reward, _, _, info = env.step(random_policy(env, rng))
            assert obs.shape == (16,) and env.observation_space.contains(obs)
            assert np.isfinite(reward)
            # The reward uses the demand that was observed before the action
            assert np.allclose(info["demand"], previous_demand)
            assert np.isclose(info["weights"].mean(), 1.0)
            expected = (info["weights"] * info["rates_mbps"]).sum() / 100.0 * info["fairness"]
            assert np.isclose(reward, expected)


@pytest.mark.parametrize("level", [0.0, 0.3, 1.0])
def test_equal_demand_matches_unweighted_reward(level):
    """Equal demands give the same reward as the default environment for the same seed and actions."""
    plain = JointIRSResourceEnv(CONFIG)
    equal = JointIRSResourceEnv(CONFIG, use_demand=True, demand_source=lambda rng, n, step: np.full(n, level))
    rng = np.random.default_rng(7)
    assert np.array_equal(plain.reset(seed=123)[0], equal.reset(seed=123)[0][:13])
    for _ in range(50):
        action = random_policy(plain, rng)
        obs_p, rew_p, *_ = plain.step(action)
        obs_e, rew_e, *_ = equal.step(action)
        assert np.array_equal(obs_p, obs_e[:13])
        assert np.isclose(rew_p, rew_e)


@pytest.mark.parametrize("use_demand", [False, True])
def test_check_env_both_modes(use_demand):
    """The Gymnasium API check passes with and without demand."""
    check_env(JointIRSResourceEnv(CONFIG, use_demand=use_demand), skip_render_check=True)
