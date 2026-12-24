"""Tests for the DDPG building blocks: the 7 checks of notebook 03 plus normalize_obs."""
import copy
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.ddpg_core import DDPGAgent, GaussianNoise, ReplayBuffer, normalize_obs, seed_everything
from src.irs_env import CONFIG, JointIRSResourceEnv

STATE_DIM = 13
ACTION_DIM = 22
BATCH_SIZE = 128


def new_agent(gamma: float = 0.99, seed: int = CONFIG["seed"]) -> DDPGAgent:
    """Create an agent with fixed start weights."""
    seed_everything(seed)
    return DDPGAgent(STATE_DIM, ACTION_DIM, gamma=gamma)


def random_transitions(n: int) -> ReplayBuffer:
    """Fill a buffer with n (at most 200) real transitions from uniform random actions, all from one episode."""
    env = JointIRSResourceEnv(CONFIG)
    buffer = ReplayBuffer(n, STATE_DIM, ACTION_DIM, seed=0)
    rng = np.random.default_rng([0, 1])  # not default_rng(0): that would replay the env's own stream
    obs, _ = env.reset(seed=0)
    for _ in range(n):
        action = rng.random(ACTION_DIM, dtype=np.float32)
        next_obs, reward, terminated, _, _ = env.step(action)
        buffer.add(obs, action, reward, next_obs, terminated)
        obs = next_obs
    return buffer


def snapshot(net: nn.Module) -> list[torch.Tensor]:
    """Return copies of all parameters of a network."""
    return [p.detach().clone() for p in net.parameters()]


@pytest.fixture(scope="module")
def buffer():
    """128 real transitions, enough for one batch."""
    return random_transitions(BATCH_SIZE)


@pytest.mark.parametrize("as_torch", [False, True])
def test_normalize_obs_with_demand(as_torch):
    """state_dim 16: geometry and SINR are scaled, demand is unchanged, and the input is not modified."""
    env = JointIRSResourceEnv(CONFIG, use_demand=True)
    first, _ = env.reset(seed=0)
    raw = np.stack([first, env.step(np.full(ACTION_DIM, 0.5, dtype=np.float32))[0]])
    assert raw.shape == (2, 16)
    expected = raw / 50.0
    expected[:, [2, 6, 10]] = (raw[:, [2, 6, 10]] - 30.0) / 15.0
    expected[:, 13:] = raw[:, 13:]

    obs = torch.from_numpy(raw.copy()) if as_torch else raw.copy()
    out = normalize_obs(obs, 16)
    assert type(out) is type(obs)
    np.testing.assert_allclose(np.asarray(out), expected, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(out)[:, 13:], raw[:, 13:])
    np.testing.assert_array_equal(np.asarray(obs), raw)


def test_shapes_and_ranges(buffer):
    """Check 1: act() returns float32 (22,) in [0, 1], without noise and with sigma 0.3."""
    agent = new_agent()
    noise = GaussianNoise(ACTION_DIM, seed=1)
    assert noise.sigma(0) == pytest.approx(0.3)
    obs = buffer.states[0]
    for action in [agent.act(obs)] + [agent.act(obs, noise.sample(0)) for _ in range(50)]:
        assert action.shape == (22,) and action.dtype == np.float32
        assert action.min() >= 0.0 and action.max() <= 1.0


def test_soft_update(buffer):
    """Check 2: targets start equal to the online networks, then move towards them without reaching them."""
    agent = new_agent()
    pairs = [(agent.actor, agent.target_actor), (agent.critic, agent.target_critic)]
    for online, target in pairs:
        assert all(torch.equal(p, q) for p, q in zip(online.parameters(), target.parameters()))

    old_targets = [snapshot(target) for _, target in pairs]
    agent.update(buffer.sample(BATCH_SIZE))
    for (online, target), old_target in zip(pairs, old_targets):
        for p, p_target, p_old in zip(online.parameters(), target.parameters(), old_target):
            assert 0.0 < (p - p_target).norm().item() < (p - p_old).norm().item()


def test_actor_gradient_isolation(buffer):
    """Check 3: the actor step changes the actor but leaves the critic as the critic step left it."""
    agent = new_agent()
    actor_before = snapshot(agent.actor)
    after_critic_step = []
    real_step = agent.critic_optimizer.step

    def recording_step() -> None:
        real_step()
        after_critic_step.append(snapshot(agent.critic))

    with mock.patch.object(agent.critic_optimizer, "step", recording_step):
        agent.update(buffer.sample(BATCH_SIZE))

    assert len(after_critic_step) == 1
    assert all(torch.equal(p, q) for p, q in zip(agent.critic.parameters(), after_critic_step[0]))
    assert not all(torch.equal(p, q) for p, q in zip(agent.actor.parameters(), actor_before))
    assert all(p.grad is None or not p.grad.any() for p in agent.critic.parameters())


@pytest.mark.parametrize("done_value", [0.0, 1.0])
def test_td_target_uses_done(done_value, buffer):
    """Check 4: the target used inside update() is r + gamma * Q' when done = 0, and only r when done = 1."""
    agent = new_agent()
    nn.init.constant_(agent.target_critic.out.bias, 50.0)  # makes Q' clearly non-zero
    s, a, r, s2, _ = buffer.sample(BATCH_SIZE)
    with torch.no_grad():
        s2_norm = normalize_obs(s2, STATE_DIM)
        q_next = agent.target_critic(s2_norm, agent.target_actor(s2_norm))
    assert q_next.abs().min() > 1.0
    expected = r if done_value == 1.0 else r + agent.gamma * q_next

    # Record the target that update() really passes to its loss, instead of recomputing the formula here
    with mock.patch.object(nn.functional, "mse_loss", wraps=nn.functional.mse_loss) as loss_spy:
        agent.update((s, a, r, s2, torch.full_like(r, done_value)))
    assert torch.allclose(loss_spy.call_args.args[1], expected, atol=1e-4)


def test_overfit_fixed_batch(buffer):
    """Check 5: 300 updates on the same transitions bring the critic loss below 0.3 of its start value."""
    agent = new_agent()
    fixed_batch = buffer.sample(BATCH_SIZE)
    losses = np.array([agent.update(fixed_batch) for _ in range(300)])
    assert np.isfinite(losses).all()
    assert losses[-1, 0] < 0.3 * losses[0, 0]


def test_save_load_round_trip(buffer, tmp_path):
    """Check 6: an agent that loads a checkpoint acts exactly like the saved one."""
    agent = new_agent()
    agent.update(buffer.sample(BATCH_SIZE))
    other = new_agent(seed=CONFIG["seed"] + 1)  # different start weights, otherwise load() would not be tested
    obs = buffer.states[0]
    assert not np.allclose(other.act(obs), agent.act(obs), atol=1e-6)

    path = str(tmp_path / "agent.pt")
    agent.save(path)
    other.load(path)
    assert np.allclose(other.act(obs), agent.act(obs))


def test_bandit(buffer):
    """Check 7: with gamma = 0 and reward -10 * mean((a - 0.7)^2), the actor learns to output about 0.7."""
    agent = new_agent(gamma=0.0)
    state = buffer.states[100]  # one constant real observation, the same one as in the notebook
    rng = np.random.default_rng(0)
    bandit_buffer = ReplayBuffer(4000, STATE_DIM, ACTION_DIM, seed=0)
    for _ in range(4000):
        action = rng.random(ACTION_DIM, dtype=np.float32)
        bandit_buffer.add(state, action, -10.0 * np.mean((action - 0.7) ** 2), state, False)

    for _ in range(2000):
        agent.update(bandit_buffer.sample(BATCH_SIZE))
    action = agent.act(state)
    assert abs(action.mean() - 0.7) < 0.1, f"action mean {action.mean():.3f}, std {action.std():.3f}"
