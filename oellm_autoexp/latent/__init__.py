"""Latent-reasoning prototypes at small scale (HF transformers + PyTorch, no Megatron).

Methods compared on GSM8K-Aug: SFT without CoT, SFT with explicit CoT, Coconut-style continuous thoughts, and
RiM (Reasoning in Memory, arXiv 2605.30343: special-token memory blocks + block-causal readouts trained in one
forward pass). See docs/nucleus_hybrid_posttraining/latent_reasoning.md.
"""
