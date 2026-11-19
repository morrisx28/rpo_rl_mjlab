"""Bounded GPU replay for AMP agent histories."""

from __future__ import annotations

import torch


class AmpReplayBuffer:
  def __init__(
    self,
    capacity: int,
    history_length: int,
    feature_dim: int,
    device: str | torch.device,
  ) -> None:
    if capacity <= 0:
      raise ValueError("AMP replay capacity must be positive")
    self.capacity = capacity
    self.data = torch.zeros(
      capacity, history_length, feature_dim, device=device, dtype=torch.float32
    )
    self.write_index = 0
    self.size = 0

  def add(self, histories: torch.Tensor) -> None:
    histories = histories.detach()
    if histories.numel() == 0:
      return
    if histories.shape[0] >= self.capacity:
      histories = histories[-self.capacity :]
    count = histories.shape[0]
    first = min(count, self.capacity - self.write_index)
    self.data[self.write_index : self.write_index + first].copy_(histories[:first])
    remaining = count - first
    if remaining:
      self.data[:remaining].copy_(histories[first:])
    self.write_index = (self.write_index + count) % self.capacity
    self.size = min(self.capacity, self.size + count)

  def sample(self, batch_size: int) -> torch.Tensor:
    if self.size == 0:
      raise RuntimeError("Cannot sample an empty AMP replay buffer")
    indices = torch.randint(self.size, (batch_size,), device=self.data.device)
    return self.data[indices]

  def state_dict(self) -> dict:
    return {
      "data": self.data[: self.size].cpu(),
      "write_index": self.write_index,
      "size": self.size,
    }

  def load_state_dict(self, state: dict) -> None:
    stored = state["data"].to(self.data.device)
    count = min(stored.shape[0], self.capacity)
    self.data[:count].copy_(stored[-count:])
    self.size = count
    self.write_index = count % self.capacity
