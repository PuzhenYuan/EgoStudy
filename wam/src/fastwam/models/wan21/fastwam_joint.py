"""Wan2.1 video backbone; unchanged FastWAM joint action, loss and eval APIs."""

from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf
from fastwam.utils.logging_config import get_logger

from ..wan22.action_dit import ActionDiT
from ..wan22.fastwam_joint import FastWAMJoint
from ..wan22.mot import MoT
from .loader import load_components

logger = get_logger(__name__)


def resolve_action_backbone_path(path):
    """Replace only the shared task's standard Wan2.2 initialization path.

    Custom paths are preserved and validated by ActionDiT.from_pretrained.
    None remains supported for old saved Wan2.1 training configs.
    """
    root = Path(__file__).resolve().parents[4]
    default_wan21 = "checkpoints/ActionDiT_linear_interp_Wan21_alphascale_512hdim.pt"
    default_wan22 = root / "checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt"
    if not path:
        return default_wan21
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    if candidate.resolve() == default_wan22.resolve():
        logger.info(
            "Wan2.1 backbone selected: replacing task action initialization %s with %s.",
            path,
            default_wan21,
        )
        return default_wan21
    return str(path)


class Wan21FastWAMJoint(FastWAMJoint):
    def __init__(self, *args, clip_encoder, **kwargs):
        super().__init__(*args, **kwargs)
        self.clip_encoder = clip_encoder
        self._restore_auxiliary_dtypes()

    def _restore_auxiliary_dtypes(self):
        self.vae.eval().requires_grad_(False).to(dtype=torch.float32)
        if hasattr(self, "clip_encoder"):
            self.clip_encoder.eval().requires_grad_(False).to(dtype=torch.float16)

    def to(self, *args, **kwargs):
        result = super().to(*args, **kwargs)
        self._restore_auxiliary_dtypes()
        return result

    def _cast_dit_dtype(self, dtype):
        # DeepSpeed calls module.bfloat16()/half() before training. Do not round
        # the frozen fp32 VAE to bf16 and then cast its damaged weights back.
        for name in ("mot", "proprio_encoder", "text_encoder"):
            module = getattr(self, name, None)
            if module is not None:
                module.to(dtype=dtype)
        self.torch_dtype = dtype
        return self

    def bfloat16(self):
        return self._cast_dit_dtype(torch.bfloat16)

    def half(self):
        return self._cast_dit_dtype(torch.float16)

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, **kwargs):
        self._restore_auxiliary_dtypes()
        with torch.autocast(self.device.type, enabled=False):
            return self.vae.encode(
                video_tensor.to(device=self.device, dtype=torch.float32),
                device=self.device,
                tiled=tiled,
                **kwargs,
            ).to(self.torch_dtype)

    @torch.no_grad()
    def _decode_latents(self, latents, **kwargs):
        self._restore_auxiliary_dtypes()
        with torch.autocast(self.device.type, enabled=False):
            return super()._decode_latents(latents.float(), **kwargs)

    @torch.no_grad()
    def _i2v_condition(self, image, num_frames, tiled=False):
        """Official I2V: encode RGB [image, zeros...], NOT zero-pad latent frames."""
        self._restore_auxiliary_dtypes()
        image = image.to(device=self.device, dtype=torch.float32)
        video = image.new_zeros(image.shape[0], 3, num_frames, *image.shape[-2:])
        video[:, :, 0] = image
        condition = self._encode_video_latents(video, tiled=tiled)
        mask = condition.new_zeros(condition.shape[0], 4, *condition.shape[2:])
        mask[:, :, 0] = 1
        with torch.autocast(self.device.type, enabled=False):
            clip = self.clip_encoder([frame.to(torch.float16).unsqueeze(1) for frame in image])
        return {
            "condition_latents": condition,
            "condition_mask": mask,
            "clip_fea": clip.to(self.torch_dtype),
        }

    def build_inputs(self, sample, tiled=False):
        inputs = super().build_inputs(sample, tiled=tiled)
        inputs["video_condition"] = self._i2v_condition(
            sample["video"][:, :, 0], sample["video"].shape[2], tiled=tiled
        )
        return inputs

    def _prepare_inference_video_condition(self, input_image, num_frames, tiled=False):
        # Unlike TI2V-5B, native I2V denoises all latent frames; conditioning is separate.
        return None, self._i2v_condition(input_image, num_frames, tiled=tiled)

    @torch.no_grad()
    def infer_action(self, **kwargs):
        kwargs["test_action_with_infer_action"] = False
        return {"action": self.infer_joint(**kwargs)["action"]}


def create_fastwam_wan21_joint(
    model_id,
    video_dit_config,
    action_dit_config,
    action_dit_pretrained_path,
    tokenizer_model_id=None,
    tokenizer_max_len=128,
    load_text_encoder=False,
    proprio_dim=None,
    skip_dit_load_from_pretrain=False,
    mot_checkpoint_mixed_attn=True,
    detach_action_grad_to_video=False,
    attention_backend="auto",
    video_scheduler=None,
    action_scheduler=None,
    text_embedding_encoder_id="wan21i2v14b480p",
    loss=None,
    model_dtype=torch.bfloat16,
    device="cuda",
):
    def plain(config):
        return (
            OmegaConf.to_container(config, resolve=True)
            if isinstance(config, DictConfig)
            else dict(config or {})
        )

    video_cfg, action_cfg = plain(video_dit_config), plain(action_dit_config)
    action_dit_pretrained_path = resolve_action_backbone_path(action_dit_pretrained_path)
    # Direct checkpoint loading only; retain the shared loader's key/shape
    # validation, but never interpolate or regenerate weights during startup.
    action = ActionDiT.from_pretrained(
        action_cfg, action_dit_pretrained_path, skip_dit_load_from_pretrain, device, model_dtype
    )
    components = load_components(
        model_id,
        video_cfg,
        device,
        model_dtype,
        load_text_encoder,
        tokenizer_model_id,
        tokenizer_max_len,
        skip_dit_load_from_pretrain,
    )
    mot = MoT(
        {"video": components.dit, "action": action},
        mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        detach_action_grad_to_video=detach_action_grad_to_video,
        attention_backend=attention_backend,
    )
    schedules = {}
    for name, config in (("video", video_scheduler), ("action", action_scheduler)):
        values = plain(config)
        schedules.update(
            {
                f"{name}_train_shift": values.get("train_shift", 5.0),
                f"{name}_infer_shift": values.get("infer_shift", 5.0),
                f"{name}_num_train_timesteps": values.get("num_train_timesteps", 1000),
            }
        )
    losses = plain(loss)
    model = Wan21FastWAMJoint(
        video_expert=components.dit,
        action_expert=action,
        mot=mot,
        vae=components.vae,
        clip_encoder=components.clip,
        text_encoder=components.text_encoder,
        tokenizer=components.tokenizer,
        text_dim=video_cfg["text_dim"],
        proprio_dim=proprio_dim,
        device=device,
        torch_dtype=model_dtype,
        **schedules,
        loss_lambda_video=losses.get("lambda_video", 1.0),
        loss_lambda_action=losses.get("lambda_action", 1.0),
    )
    model.model_paths = {
        "video_dit": str(Path(model_id)),
        "action_dit_backbone": action_dit_pretrained_path,
    }
    return model
