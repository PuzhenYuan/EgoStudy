import hashlib
import os

import torch

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def load_text_context(directory, encoder_id, context_len, prompt):
    if directory is None:
        raise ValueError("text_embedding_cache_dir is not set.")
    cache_dir = directory
    os.makedirs(cache_dir, exist_ok=True)
    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{context_len}.{encoder_id}.pt")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"Missing text embedding cache: {cache_path}. Run scripts/precompute_text_embeds.py first."
        )
    payload = torch.load(cache_path, map_location="cpu")
    context = payload["context"]
    context_mask = payload["mask"].bool()
    if context.ndim != 2:
        raise ValueError(
            f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
        )
    if context_mask.ndim != 1:
        raise ValueError(
            f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
        )
    if context.shape[0] != context_len:
        raise ValueError(
            f"Cached context_len mismatch: expected {context_len}, got {context.shape[0]} in {cache_path}"
        )
    if context_mask.shape[0] != context_len:
        raise ValueError(
            f"Cached mask_len mismatch: expected {context_len}, got {context_mask.shape[0]} in {cache_path}"
        )

    return context, context_mask
