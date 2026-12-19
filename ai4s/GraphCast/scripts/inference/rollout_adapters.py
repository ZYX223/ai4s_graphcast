"""Compatibility imports for callers of the original rollout adapter module."""

if __package__ == "scripts.inference":
    from ..platforms.rollout import RolloutAdapter, load_rollout_forcings, rollout_adapter
else:
    from platforms.rollout import RolloutAdapter, load_rollout_forcings, rollout_adapter

__all__ = ["RolloutAdapter", "load_rollout_forcings", "rollout_adapter"]
