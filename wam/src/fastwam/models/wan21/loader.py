"""Strict local loading of official Wan2.1 weights (not Diffusers layout)."""

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from fastwam.utils.logging_config import get_logger

from ..wan22.helpers.io import load_state_dict
from ..wan22.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder
from ..wan22.wan_video_vae import WanVideoVAE
from .wan_video_clip import WanImageEncoderCLIP
from .wan_video_dit import WanVideoDiT, precompute_freqs_cis_3d

logger = get_logger(__name__)


def load_video(model_id, config=None, device="cpu", dtype=torch.bfloat16, skip=False):
    root = Path(model_id)
    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Expected native Wan2.1 directory with config.json: {root}")
    cfg = {k: v for k, v in json.loads(config_path.read_text()).items() if not k.startswith("_")}
    cfg.update(config or {})
    unknown = set(cfg) - set(inspect.signature(WanVideoDiT).parameters)
    if unknown:
        raise ValueError(f"Unknown Wan2.1 DiT config keys: {sorted(unknown)}")
    with torch.device("meta"):
        model = WanVideoDiT(**cfg)
    paths = sorted(root.glob("diffusion_pytorch_model*.safetensors"))
    if skip:
        # Cast meta tensors first: avoid allocating a full fp32 video model on GPU.
        # Every parameter is subsequently overwritten by the strict checkpoint load.
        model.to(dtype=dtype).to_empty(device=device)
    else:
        if not paths:
            raise FileNotFoundError(f"No official DiT safetensors under {root}")
        logger.info("Loading native Wan2.1 I2V DiT from %s (%d shards, strict=True).", root, len(paths))
        state = load_state_dict([str(p) for p in paths], torch_dtype=dtype, device="cpu")
        model.load_state_dict(state, strict=True, assign=True)
        model.to(device=device, dtype=dtype)
    model.freqs = precompute_freqs_cis_3d(model.attn_head_dim)
    return model


def load_text(model_id, tokenizer_model_id=None, tokenizer_max_len=128, device="cpu", dtype=torch.bfloat16):
    root = Path(model_id)
    with torch.device("meta"):
        encoder = WanTextEncoder()
    state = load_state_dict(str(root / "models_t5_umt5-xxl-enc-bf16.pth"), torch_dtype=dtype, device="cpu")
    encoder.load_state_dict(state, strict=True, assign=True)
    encoder = encoder.eval().requires_grad_(False).to(device=device, dtype=dtype)
    tokenizer = HuggingfaceTokenizer(
        name=str(tokenizer_model_id or root / "google/umt5-xxl"),
        seq_len=tokenizer_max_len,
        clean="whitespace",
    )
    return encoder, tokenizer


def load_components(
    model_id,
    video_dit_config,
    device,
    dtype,
    load_text_encoder=False,
    tokenizer_model_id=None,
    tokenizer_max_len=128,
    skip=False,
):
    root = Path(model_id)
    video = load_video(root, video_dit_config, device, dtype, skip)
    vae = WanVideoVAE(z_dim=16)
    vae_state = load_state_dict(str(root / "Wan2.1_VAE.pth"), torch_dtype=torch.float32, device="cpu")
    vae_state = vae_state.get("model_state", vae_state)
    if not any(key.startswith("model.") for key in vae_state):
        vae_state = {f"model.{key}": value for key, value in vae_state.items()}
    vae.load_state_dict(vae_state, strict=True)
    vae = vae.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    clip = WanImageEncoderCLIP()
    clip_state = load_state_dict(
        str(root / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"),
        torch_dtype=torch.float16,
        device="cpu",
    )
    clip_state = {k: v for k, v in clip_state.items() if k.startswith("visual.") or k == "log_scale"}
    clip.load_state_dict(clip_state, strict=True)
    clip = clip.eval().requires_grad_(False).to(device=device, dtype=torch.float16)
    text, tokenizer = (
        load_text(root, tokenizer_model_id, tokenizer_max_len, device, dtype)
        if load_text_encoder
        else (None, None)
    )
    return SimpleNamespace(dit=video, vae=vae, clip=clip, text_encoder=text, tokenizer=tokenizer)
