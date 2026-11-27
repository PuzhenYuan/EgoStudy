# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025].
# Adapted for the StarVLA action interface.
# Action repeat is inspired by CogACT


import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from .shifted_flow import from_config

from .action_encoder import ActionEncoder
from .dit import DiT


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


DiTConfig = {
    "DiT-B": {"input_embedding_dim": 768, "attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-L": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
}


class FlowmatchingActionHead(nn.Module):
    def __init__(
        self,
        full_config,
    ):
        super().__init__()
        config = full_config.framework.action_model
        self.full_config = full_config

        # The Qwen checkpoint supplies the cross-attention width.
        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]
        self.input_embedding_dim = action_model_cfg["input_embedding_dim"]

        diffusion_model_cfg = config.diffusion_model_cfg
        diffusion_model_cfg = {**action_model_cfg, **diffusion_model_cfg}
        self.model = DiT(**diffusion_model_cfg)

        self.action_horizon = int(config.action_horizon)

        self.action_dim = config.action_dim

        self.num_inference_timesteps = config.num_inference_timesteps

        self.hidden_size = config.hidden_size

        self.state_encoder = (
            MLP(
                input_dim=config.state_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.input_embedding_dim,
            )
            if config.state_dim
            else None
        )

        self.action_encoder = ActionEncoder(
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = MLP(
            input_dim=self.model.config.output_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.flow_schedule = from_config(config)
        self.beta_dist = (
            Beta(config.noise_beta_alpha, config.noise_beta_beta) if self.flow_schedule is None else None
        )
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config
        # Optional scalar at the VLM/action-head interface. No parameters or
        # checkpoint shapes change; 1.0 preserves native/legacy behavior.
        self.vlm_feature_scale = float(config.get("vlm_feature_scale", 1.0))
        if not math.isfinite(self.vlm_feature_scale) or self.vlm_feature_scale <= 0:
            raise ValueError("vlm_feature_scale must be finite and positive")

    def sample_time(self, batch_size, device, dtype):
        if self.flow_schedule is not None:
            return self.flow_schedule.sample(batch_size, device, dtype)
        sample = (
            self.beta_dist.sample([batch_size]).to(device, dtype=dtype).clamp(max=self.config.noise_s)
        )
        return (self.config.noise_s - sample) / self.config.noise_s

    def forward(
        self,
        vl_embs: torch.Tensor,
        actions: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask=None,
        return_denoising_details: bool = False,
        action_valid_mask=None,
    ):
        """
        vl_embs: shape (B, seq_length, feature_dim)
        actions: shape (B, action_horizon, action_dim)
        """
        device = vl_embs.device
        vl_embs = vl_embs * self.vlm_feature_scale

        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        if self.flow_schedule is not None:
            # sigma=1 is noise; predict noise-data and integrate toward sigma=0.
            sigma = (t / self.flow_schedule.steps).to(actions.dtype)
            noisy_trajectory = (1 - sigma) * actions + sigma * noise
            velocity = noise - actions
            t_discretized = t[:, 0, 0]  # continuous sigma * 1000, no integer buckets
        else:
            noisy_trajectory = (1 - t) * noise + t * actions
            velocity = actions - noise
            t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized)

        # embed state
        state_features = self.state_encoder(state) if state is not None else None

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        sa_embs = (
            torch.cat((state_features, future_tokens, action_features), dim=1)
            if state_features is not None
            else torch.cat((future_tokens, action_features), dim=1)
        )

        # Join VLM features with state and action embedding along sequence dimension.
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
        )
        pred = self.action_decoder(model_output)
        pred_actions = pred[:, -actions.shape[1] :]

        # Optional RoboCasa waist weighting: retain the exact old-coordinate
        # coefficient/denominator, only increase the three new coordinates.
        coordinate_weights = None
        waist_weight = float(self.config.get("waist_loss_weight", 1.0))
        if waist_weight != 1:
            if self.action_dim != 111 or not math.isfinite(waist_weight) or waist_weight <= 0:
                raise ValueError("waist_loss_weight requires action111 and a positive finite weight")
            coordinate_weights = torch.ones(111, device=pred_actions.device, dtype=torch.float32)
            coordinate_weights[108:] = waist_weight

        # Slice out only the action portion of pred and target.
        if self.flow_schedule is not None:
            from .masked_loss import masked_mse_per_sample

            per_sample = masked_mse_per_sample(
                pred_actions, velocity, action_valid_mask, coordinate_weights
            )
            loss = (per_sample * self.flow_schedule.weight(t[:, 0, 0])).mean()
            clean_estimate = noisy_trajectory - sigma * pred_actions
        else:
            if action_valid_mask is None and coordinate_weights is None:
                loss = ((pred_actions - velocity) ** 2).mean()
            else:
                from .masked_loss import masked_mse_per_sample

                loss = masked_mse_per_sample(
                    pred_actions, velocity, action_valid_mask, coordinate_weights
                ).mean()
            clean_estimate = noisy_trajectory + (1 - t) * pred_actions
        if return_denoising_details:
            # One-step estimate from a randomly noised target, distinct from
            # predict_action's complete integration starting at pure noise.
            return {"loss": loss, "predicted_actions": clean_estimate, "timesteps": t[:, 0, 0]}
        return loss

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask=None,
    ) -> torch.Tensor:
        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        vl_embs = vl_embs * self.vlm_feature_scale
        actions = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps
        schedule = (
            self.flow_schedule.inference(num_steps, device, actions.dtype)
            if self.flow_schedule is not None
            else None
        )

        state_features = self.state_encoder(state) if state is not None else None

        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(size=(batch_size,), fill_value=t_discretized, device=device)
            if schedule is not None:
                timesteps_tensor = schedule[0][t].expand(batch_size)
                dt = schedule[1][t]
            action_features = self.action_encoder(actions, timesteps_tensor)
            # Maybe add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
            sa_embs = (
                torch.cat((state_features, future_tokens, action_features), dim=1)
                if state_features is not None
                else torch.cat((future_tokens, action_features), dim=1)
            )

            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                encoder_attention_mask=encoder_attention_mask,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output)

            pred_velocity = pred[:, -self.action_horizon :]

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.

    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return FlowmatchingActionHead(full_config=config)
