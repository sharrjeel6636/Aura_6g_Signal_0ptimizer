"""Tests for the baseline policies and evaluate_policy."""
import numpy as np
import pytest

from src.baselines import BASELINES, EXTRA_BASELINES, evaluate_policy
from src.irs_env import CONFIG, JointIRSResourceEnv

ALL_BASELINES = {**BASELINES, **EXTRA_BASELINES}
SEED_START = 10000


@pytest.fixture(scope="module")
def random_observations():
    """50 reproducible random observations covering the whole observation space."""
    space = JointIRSResourceEnv(CONFIG).observation_space
    space.seed(0)
    return [space.sample() for _ in range(50)]


@pytest.fixture(scope="module")
def ten_episode_results():
    """Results of the three document baselines on seeds 10000..10009."""
    env = JointIRSResourceEnv(CONFIG)
    return {name: evaluate_policy(env, factory, 10, SEED_START) for name, factory in BASELINES.items()}


def test_baseline_names():
    """The document baselines must keep exactly these names."""
    assert list(BASELINES) == ["Random", "Equal-split", "Greedy"]
    assert not set(BASELINES) & set(EXTRA_BASELINES)


@pytest.mark.parametrize("name", ALL_BASELINES)
def test_action_format(name, random_observations):
    """Every action is float32, shape (22,), with values in [0, 1]."""
    policy = ALL_BASELINES[name](SEED_START)
    for obs in random_observations:
        action = policy(obs)
        assert action.shape == (22,)
        assert action.dtype == np.float32
        assert np.all((action >= 0.0) & (action <= 1.0))


@pytest.mark.parametrize("name", ALL_BASELINES)
def test_same_seed_same_actions(name, random_observations):
    """Two policies made with the same seed return exactly the same actions."""
    policy_a, policy_b = ALL_BASELINES[name](SEED_START), ALL_BASELINES[name](SEED_START)
    for obs in random_observations:
        np.testing.assert_array_equal(policy_a(obs), policy_b(obs))


@pytest.mark.parametrize("best_user", [0, 1, 2])
def test_greedy_favours_highest_sinr(best_user, random_observations):
    """The user with the highest last SINR gets 0.7 of power and bandwidth, the others 0.15 each."""
    obs = random_observations[0].copy()
    obs[[2, 6, 10]] = [5.0, 10.0, 15.0]
    obs[4 * best_user + 2] = 40.0
    expected = np.full(3, 0.15)
    expected[best_user] = 0.7

    action = BASELINES["Greedy"](SEED_START)(obs)
    np.testing.assert_allclose(action[16:19], expected, atol=1e-6)
    np.testing.assert_allclose(action[19:22], expected, atol=1e-6)


def test_baseline_ordering(ten_episode_results):
    """Equal-split earns more reward than Random, and Greedy is less fair than Equal-split."""
    mean = {name: df.mean() for name, df in ten_episode_results.items()}
    assert mean["Equal-split"]["reward"] > mean["Random"]["reward"]
    assert mean["Greedy"]["fairness"] < mean["Equal-split"]["fairness"]


def test_evaluate_policy_table(ten_episode_results):
    """One row per episode, the documented columns, and return = mean reward * 200 steps."""
    for df in ten_episode_results.values():
        assert list(df.columns) == ["seed", "throughput_mbps", "fairness", "sinr_db", "reward", "episode_return"]
        assert df["seed"].tolist() == list(range(SEED_START, SEED_START + 10))
        np.testing.assert_allclose(df["episode_return"], df["reward"] * 200)


def test_positions_do_not_depend_on_policy():
    """Paired comparison: the same seed gives the same user positions under two different policies."""
    trajectories = []
    for name in ["Random", "Greedy"]:
        env = JointIRSResourceEnv(CONFIG)
        obs, _ = env.reset(seed=SEED_START)
        policy = BASELINES[name](SEED_START)
        positions = [env.user_positions.copy()]
        truncated = False
        while not truncated:
            obs, _, _, truncated, _ = env.step(policy(obs))
            positions.append(env.user_positions.copy())
        trajectories.append(np.array(positions))

    assert not np.array_equal(trajectories[0][0], trajectories[0][-1])  # users really moved
    np.testing.assert_array_equal(trajectories[0], trajectories[1])
