from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.termination_manager import TerminationManager
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class DelayedTerminationManager(TerminationManager):
    """TerminationManager subclass that delays reset for a subset of envs.

    For delay envs, when a termination is triggered the reset signal is
    suppressed and a counter starts incrementing. Once the counter reaches
    ``max_delay_steps``, the reset signal is released and the counter resets.
    """

    def __init__(
        self,
        base: TerminationManager,
        delay_env_mask: torch.Tensor,
        max_delay_steps: int,
        immediate_termination_names: tuple[str, ...] = (),
    ) -> None:
        # Steal all internal state from the base manager (avoid re-init).
        self.__dict__.update(base.__dict__)
        self._delay_env_mask = delay_env_mask          # (num_envs,) bool
        self._delay_counters = torch.zeros_like(delay_env_mask, dtype=torch.long)
        self._max_delay_steps = max_delay_steps
        unknown_names = set(immediate_termination_names) - set(self.active_terms)
        if unknown_names:
            raise ValueError(
                f"Unknown immediate termination terms: {sorted(unknown_names)}"
            )
        self._immediate_termination_names = immediate_termination_names

    def set_delay_env_ratio(self, ratio: float) -> int:
        """Update how many envs use delayed termination."""
        target_count = int(self._delay_env_mask.numel() * max(0.0, min(1.0, ratio)))
        current_count = int(torch.sum(self._delay_env_mask).item())
        if target_count == current_count:
            return current_count

        if target_count > current_count:
            candidates = torch.nonzero(~self._delay_env_mask, as_tuple=False).flatten()
            num_add = min(target_count - current_count, candidates.numel())
            if num_add > 0:
                selected = candidates[torch.randperm(candidates.numel(), device=candidates.device)[:num_add]]
                self._delay_env_mask[selected] = True
        else:
            candidates = torch.nonzero(self._delay_env_mask, as_tuple=False).flatten()
            num_remove = min(current_count - target_count, candidates.numel())
            if num_remove > 0:
                selected = candidates[torch.randperm(candidates.numel(), device=candidates.device)[:num_remove]]
                self._delay_env_mask[selected] = False
                self._delay_counters[selected] = 0

        return int(torch.sum(self._delay_env_mask).item())

    def compute(self) -> torch.Tensor:
        dones = super().compute()  # fills _truncated_buf, _terminated_buf

        if self._max_delay_steps <= 0:
            return dones

        immediate_dones = torch.zeros_like(dones)
        for name in self._immediate_termination_names:
            immediate_dones |= self.get_term(name)
        self._delay_counters[immediate_dones] = 0

        # For delay envs that just got a done signal, increment counter.
        delay_and_done = self._delay_env_mask & dones & ~immediate_dones
        self._delay_counters[delay_and_done] += 1

        # Delay envs whose counter hasn't reached threshold: suppress reset.
        not_ready = delay_and_done & (self._delay_counters < self._max_delay_steps)
        # self._truncated_buf[not_ready] = False
        self._terminated_buf[not_ready] = False

        # Delay envs whose counter reached threshold: allow reset, clear counter.
        ready = delay_and_done & (self._delay_counters >= self._max_delay_steps)
        self._delay_counters[ready] = 0

        # Clear counters for delay envs that are NOT done (env recovered on its own).
        self._delay_counters[self._delay_env_mask & ~dones] = 0

        return self._truncated_buf | self._terminated_buf
