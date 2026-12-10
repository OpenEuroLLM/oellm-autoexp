"""Power-distribution sampling (Karan & Du 2025) -- see power.py and docs/nucleus_hybrid_posttraining/power_sampling.md."""

from .power import PowerConfig, PowerResult, Segment, expected_tokens, power_sample, run_chains

__all__ = ["PowerConfig", "PowerResult", "Segment", "expected_tokens", "power_sample", "run_chains"]
