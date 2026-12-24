"""DDPG building blocks for JointIRSResourceEnv: scaling, networks, replay buffer, noise and the agent.

The agent and the buffer work with raw observations; normalize_obs is applied only inside the agent.
"""
import copy
import random

import numpy as np
import torch
import torch.nn as nn


def get_device() -> torch.device:
    """Return the GPU if there is one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


DEVICE = get_device()  # shared by the buffer and the agent, so batches and networks are always on the same device

POS_SCALE = 50.0         # grid size in metres
SINR_CENTER_DB = 30.0    # typical SINR in this environment
SINR_SCALE_DB = 15.0
NUM_GEOMETRY = 13        # indices 0..12: three user blocks of 4 plus the BS-IRS distance
SINR_SLICE = slice(2, 12, 4)  # indices 2, 6, 10


def seed_everything(seed: int) -> None:
    """Seed random, numpy and torch, so weights, noise and replay sampling are repeatable.

    The environment has its own generator: seed it with env.reset(seed=...).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_obs(obs: np.ndarray | torch.Tensor, state_dim: int) -> np.ndarray | torch.Tensor:
    """Scale raw observations to a similar range for the networks; returns a new array or tensor of the same type.

    Accepts shape (state_dim,) or (batch, state_dim), with state_dim 13, or 16 when demand is included.
    """
    assert state_dim in (13, 16), f"state_dim must be 13 or 16, got {state_dim}"
    assert obs.ndim in (1, 2) and obs.shape[-1] == state_dim, f"bad observation shape {tuple(obs.shape)}"

    # Copy first: the replay buffer must keep the raw values
    out = obs.clone() if isinstance(obs, torch.Tensor) else obs.copy()
    out[..., :NUM_GEOMETRY] = obs[..., :NUM_GEOMETRY] / POS_SCALE  # positions and distances
    out[..., SINR_SLICE] = (obs[..., SINR_SLICE] - SINR_CENTER_DB) / SINR_SCALE_DB
    return out  # demand (13..15) is already in [0, 1], so it stays unchanged


class Actor(nn.Module):
    """Deterministic policy: maps an already normalised state to an action in [0, 1]."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256) -> None:
        """Build two ReLU hidden layers and a sigmoid output layer."""
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, action_dim)
        # Small last-layer weights: first actions are near 0.5, where the sigmoid gradient is largest
        nn.init.uniform_(self.out.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return actions of shape (..., action_dim); x must already be normalised with normalize_obs."""
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return torch.sigmoid(self.out(x))


class Critic(nn.Module):
    """Q-network: estimates the discounted return of taking an action in an already normalised state."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256) -> None:
        """Build two ReLU hidden layers and a linear output of size 1."""
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        # Small last-layer weights: first Q-values are near 0, so early TD targets are not random large numbers
        nn.init.uniform_(self.out.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Return Q(state, action) of shape (batch, 1); state must already be normalised with normalize_obs."""
        x = torch.cat([state, action], dim=-1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)  # no activation: Q-values are not bounded


class ReplayBuffer:
    """Fixed-size ring buffer of transitions; states are stored raw, the agent normalises them when it uses them."""

    def __init__(self, capacity: int, state_dim: int, action_dim: int, seed: int) -> None:
        """Preallocate all arrays, so memory use is known from the start and add() never allocates."""
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.position = 0  # where the next transition is written
        self.size = 0
        self.rng = np.random.default_rng(seed)  # own generator: sampling does not disturb other randomness

    def add(self, s: np.ndarray, a: np.ndarray, r: float, s2: np.ndarray, done: bool) -> None:
        """Store one transition, overwriting the oldest one when full. Pass done=terminated, never truncated."""
        i = self.position
        self.states[i] = s
        self.actions[i] = a
        self.rewards[i] = r
        self.next_states[i] = s2
        self.dones[i] = done
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Return a uniform random batch (s, a, r, s2, done) as float32 tensors on DEVICE."""
        if self.size < batch_size:
            raise ValueError(f"cannot sample {batch_size} transitions, the buffer holds only {self.size}")
        # With replacement: fast, and repeats are rare once the buffer is much larger than the batch
        idx = self.rng.integers(0, self.size, size=batch_size)
        arrays = (self.states, self.actions, self.rewards, self.next_states, self.dones)
        return tuple(torch.as_tensor(array[idx], device=DEVICE) for array in arrays)

    def __len__(self) -> int:
        """Return the number of stored transitions."""
        return self.size


class GaussianNoise:
    """Exploration noise N(0, sigma^2) whose sigma decays linearly over the first episodes, then stays constant."""

    def __init__(self, action_dim: int, sigma_start: float = 0.3, sigma_end: float = 0.05,
                 decay_episodes: int = 1400, seed: int = 0) -> None:
        """Store the decay schedule and create an own random generator."""
        self.action_dim = action_dim
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.decay_episodes = decay_episodes
        self.rng = np.random.default_rng(seed)  # own generator: exploration is repeatable on its own

    def sigma(self, episode: int) -> float:
        """Return the noise standard deviation for this episode (counted from 0)."""
        progress = min(episode / self.decay_episodes, 1.0)
        return self.sigma_start + progress * (self.sigma_end - self.sigma_start)

    def sample(self, episode: int) -> np.ndarray:
        """Return float32 noise of shape (action_dim,); the agent adds it to the action and clips to [0, 1]."""
        return self.rng.normal(0.0, self.sigma(episode), size=self.action_dim).astype(np.float32)


class DDPGAgent:
    """DDPG agent: actor, critic, their target copies and the update step. Takes raw observations everywhere."""

    def __init__(self, state_dim: int, action_dim: int, actor_lr: float = 1e-4, critic_lr: float = 1e-3,
                 gamma: float = 0.99, tau: float = 0.005, hidden: int = 256, grad_clip: float = 1.0) -> None:
        """Create the four networks on DEVICE and one Adam optimizer each for the actor and the critic."""
        self.state_dim = state_dim
        self.gamma = gamma
        self.tau = tau
        self.grad_clip = grad_clip

        self.actor = Actor(state_dim, action_dim, hidden).to(DEVICE)
        self.critic = Critic(state_dim, action_dim, hidden).to(DEVICE)
        # Targets start as exact copies and follow slowly, so the TD target does not chase itself
        self.target_actor = copy.deepcopy(self.actor).requires_grad_(False)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)

        # The critic learns faster, because the actor can only be as good as the critic's gradient
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

    def act(self, obs: np.ndarray, noise: np.ndarray | None = None) -> np.ndarray:
        """Return a float32 action in [0, 1] for one raw observation, with exploration noise if given."""
        state = torch.as_tensor(normalize_obs(obs, self.state_dim), dtype=torch.float32, device=DEVICE)
        with torch.no_grad():  # no gradients are needed to act, which saves time
            action = self.actor(state).cpu().numpy()
        if noise is not None:
            action = action + noise
        # Clip here, so the replay buffer stores the action the environment really uses
        return np.clip(action, 0.0, 1.0).astype(np.float32)

    def update(self, batch: tuple[torch.Tensor, ...]) -> tuple[float, float]:
        """Do one critic step, one actor step and one soft target update; return (critic_loss, actor_loss)."""
        s, a, r, s2, done = batch
        # The buffer holds raw states, the networks expect normalised ones
        s = normalize_obs(s, self.state_dim)
        s2 = normalize_obs(s2, self.state_dim)

        # 1. TD target. no_grad: the target is a fixed label, the critic must not change it to lower its loss.
        # done is terminated, never truncated, so the value of s2 still counts at step 200.
        with torch.no_grad():
            y = r + self.gamma * (1.0 - done) * self.target_critic(s2, self.target_actor(s2))

        # 2. Critic step: move Q(s, a) towards the TD target
        critic_loss = nn.functional.mse_loss(self.critic(s, a), y)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        # Clipping keeps one batch with large TD errors from wrecking the critic
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.critic_optimizer.step()

        # 3. Actor step: change the actions so that the critic rates them higher (minus: optimizers minimise)
        actor_loss = -self.critic(s, self.actor(s)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        # The backward pass also filled the critic's gradients: clear them, so nothing leaks into its next step
        self.critic_optimizer.zero_grad()

        # 4. Targets follow the online networks slowly, which keeps the TD target stable
        self._soft_update(self.actor, self.target_actor)
        self._soft_update(self.critic, self.target_critic)
        return critic_loss.item(), actor_loss.item()

    def _soft_update(self, online: nn.Module, target: nn.Module) -> None:
        """Set target = tau * online + (1 - tau) * target, in place."""
        with torch.no_grad():
            for p, p_target in zip(online.parameters(), target.parameters()):
                p_target.mul_(1.0 - self.tau).add_(self.tau * p)

    def _parts(self) -> dict[str, nn.Module | torch.optim.Optimizer]:
        """Return everything a checkpoint must contain; save and load share this list so they cannot differ."""
        return {
            "actor": self.actor,
            "critic": self.critic,
            "target_actor": self.target_actor,
            "target_critic": self.target_critic,
            # Adam keeps running averages: without them, resumed training would differ from uninterrupted training
            "actor_optimizer": self.actor_optimizer,
            "critic_optimizer": self.critic_optimizer,
        }

    def save(self, path: str) -> None:
        """Write all networks and optimizers to one file."""
        torch.save({name: part.state_dict() for name, part in self._parts().items()}, path)

    def load(self, path: str) -> None:
        """Restore all networks and optimizers from a file written by save()."""
        # map_location: a file saved on a Colab GPU must also load on a CPU-only PC
        # weights_only: load plain data only, never run code hidden in a file
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
        for name, part in self._parts().items():
            part.load_state_dict(checkpoint[name])
