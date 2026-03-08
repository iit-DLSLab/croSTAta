from collections import deque
from typing import Any, Dict, Optional, Tuple, Type, Union

import torch
import torch.nn.functional as F
from bitsandbytes import optim
from gymnasium import spaces
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import Schedule
from torch import Tensor, nn

from algos.arch.modules.transformer import Decoder, EncoderCNN, EncoderMLP
from common.utils import pad_tensors


class DecoderOnlyTransformerPolicy(BasePolicy):
    """
    Transformer-based policy for robotics control tasks.

    This policy uses a transformer decoder architecture to predict robot joint actions
    based on visual observations (camera images) and proprioceptive state information.
    It maintains an internal memory mechanism with a sliding window to handle sequential
    decision-making while limiting memory growth.

    The architecture consists of:
    - CNN encoder for processing visual observations
    - MLP encoder for proprioceptive state
    - Transformer decoder for action prediction

    Args:
        observation_space: Gymnasium observation space containing 'state' and 'images'
        action_space: Gymnasium action space for joint control
        lr_schedule: Learning rate schedule function
        dim_decoder: Dimension of transformer decoder (default: 512)
        n_decoder_layers: Number of transformer decoder layers (default: 4)
        n_decoder_heads: Number of attention heads (default: 8)
        decoder_ff_act: Activation function for feedforward layers (default: 'gelu')
        pre_norm: Whether to use pre-normalization (default: True)
        dropout: Dropout rate (default: 0.1)
        use_rmsnorm: Whether to use RMSNorm instead of LayerNorm (default: True)
        sa_flag: Enable self-attention (default: True)
        ca_flag: Enable cross-attention (default: True)
        sta_flag: Enable spatio-temporal attention (default: True)
        sta_residual: STA implementation as residual connection over standard attention (default: False)
        noise: Enable random camera masking during training (default: False)
        sta_norm: STA normalization type (default: None)
        action_horizon: Number of steps to consider in temporal sequences both train and inference (default: 16)
        features_extractor_class: Custom feature extractor class
        features_extractor_kwargs: Arguments for feature extractor
        optimizer_class: Optimizer class (default: bitsandbytes Adam)
        optimizer_kwargs: Optimizer arguments
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        n_encoder_patches: int = 16,
        dim_decoder: int = 512,
        n_decoder_layers: int = 4,
        n_decoder_heads: int = 8,
        decoder_ff_act: str = "gelu",
        pre_norm: bool = True,
        dropout: float = 0.1,
        use_rmsnorm: bool = True,
        sa_flag: bool = True,
        ca_flag: bool = True,
        sta_flag: bool = True,
        sta_residual: bool = False,
        noise: bool = False,
        sta_norm: Optional[str] = None,
        action_horizon: int = 16,
        features_extractor_class: Type[BaseFeaturesExtractor] = None,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        optimizer_class: Type[torch.optim.Optimizer] = optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ):
        super().__init__(
            observation_space,
            action_space,
            features_extractor_class,
            features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )
        self.n_encoder_patches = n_encoder_patches
        self.dim_decoder = dim_decoder
        self.sa_flag = bool(sa_flag)
        self.ca_flag = bool(ca_flag)
        self.sta_flag = bool(sta_flag)
        self.sta_residual = bool(sta_residual)
        self.random_mask_cameras = noise
        self.sta_norm = sta_norm
        self.n_joints = action_space.shape[-1]
        self.action_horizon = action_horizon
        # vars for masked inference (robustness test)
        self.min_mask_duration = 2
        self.max_mask_duration = 15
        self.mask_probability = 0.1

        # Input
        self.decoder_pos_embed = nn.Embedding(self.n_joints, self.dim_decoder)
        # Process
        self.encoderCNN = EncoderCNN(self.dim_decoder, self.n_encoder_patches)
        self.encoderMLP = EncoderMLP(self.observation_space["state"].shape[0], self.encoderCNN.out_features)
        self.state_net = nn.Sequential(nn.Linear(self.observation_space["state"].shape[0], self.dim_decoder))
        self.decoder = Decoder(
            self.dim_decoder,
            self.encoderCNN.out_features,
            n_decoder_layers,
            n_decoder_heads,
            decoder_ff_act,
            pre_norm,
            dropout,
            use_rmsnorm,
            use_cross_attn=False,
            sa_flag=True,
            ca_flag=False,
            sta_flag=False,
            sta_residual=False,
            sta_norm=None,
        )
        # Output
        self.action_net = nn.Linear(self.dim_decoder, 1)

        self.apply(self._init_weights)

        # Setup optimizer with initial learning rate
        if optimizer_kwargs is None:
            optimizer_kwargs = {}
            # Small values to avoid NaN in Adam optimizer
            if optimizer_class == torch.optim.Adam:
                optimizer_kwargs["eps"] = 1e-8

        param_groups = [
            {"params": self.parameters(), "lr": lr_schedule},
        ]
        self.optimizer = optimizer_class(param_groups, **optimizer_kwargs)

    def _init_weights(self, module):
        """
        Initialize model weights using standard transformer initialization.

        Args:
            module: PyTorch module to initialize
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(
        self, obs: Dict[str, Tensor], memory: torch.Tensor, memory_mask: torch.Tensor
    ) -> Tuple[Tensor, Union[Tuple[Tensor, Tensor], Tuple[None, None]]]:
        """
        Forward pass for single timestep with memory.

        Processes current observations through encoders, combines with memory,
        and generates action predictions via transformer decoder.
        Note: expects input normalized and gives un-normalized output.

        Args:
            obs: Dictionary containing:
                - 'state': Proprioceptive state tensor [B, state_dim]
                - 'images': Camera images tensor [B, num_cameras, C, H, W]
            memory: Previous attention cache from transformer decoder
            memory_mask: Attention mask for memory

        Returns:
            Tuple containing:
            - joint_deltas: Predicted joint action deltas [B, n_joints]
            - memory: Updated attention cache for next timestep
            - mask: Updated attention mask
        """
        state, images = obs["state"], obs["images"]
        bs, num_cameras, c, h, w = images.shape  # (bs, num_cam, C, H, W)

        encoder_out = self.encoderCNN(images.reshape(bs * num_cameras, c, h, w)).reshape(
            bs, -1, self.encoderCNN.out_features
        )  # (B, s, E)

        # Blank tokens + positional embeddings then pass through the decoder
        blank_tokens = torch.zeros((bs, self.n_joints, self.dim_decoder), device=self.device)  # [B, n, D]
        dec_pos_embed = self.decoder_pos_embed.weight[: self.n_joints].unsqueeze(0).expand(bs, -1, -1).clone()
        tokens_in = dec_pos_embed + blank_tokens + self.state_net(state)[:, None, :].repeat(1, self.n_joints, 1)
        tokens_in = torch.cat([encoder_out, self.encoderMLP(obs["state"]).unsqueeze(-2), tokens_in], -2)  # (B, s+1, E)

        decoder_out, memory, mask = self.decoder(
            tokens_in,
            None,
            decoder_pos_embed=None,
            encoder_pos_embed=None,
            attn_cache=memory,
            mask_cache=memory_mask,
        )  # (B, n, D)

        joint_deltas = self.action_net(decoder_out[:, : self.n_joints]).squeeze(-1)  # (B, n)

        return joint_deltas, memory, mask

    def forward_batch(self, obs: Dict[str, Tensor]) -> Tensor:
        """
        Forward pass for batched sequential data.
        Processes sequences of observations without maintaining memory state.
        Used for training and batch evaluation.
        Note: expects input normalized and gives un-normalized output.

        Args:
            obs: Dictionary containing:
                - 'state': State sequences [B, T, state_dim]
                - 'images': Image sequences [B, T, num_cameras, C, H, W]

        Returns:
            joint_deltas: Predicted joint action deltas [B, T, n_joints]
        """
        state, images = obs["state"], obs["images"]
        bs, time_seq, num_cameras, c, h, w = images.shape  # (B, num_cam, C, H, W)

        # Features extraction
        encoder_out = self.encoderCNN(images.reshape(bs * time_seq * num_cameras, c, h, w)).reshape(
            bs, time_seq, -1, self.encoderCNN.out_features
        )  # (B, T, s, E)

        # Blank tokens + positional embeddings + joint state initialization then pass through the decoder
        blank_tokens = torch.zeros((bs, time_seq, self.n_joints, self.dim_decoder), device=self.device)  # [B, T, n, D]
        dec_pos_embed = self.decoder_pos_embed.weight[: self.n_joints].unsqueeze(0).expand(bs, time_seq, -1, -1).clone()
        tokens_in = (
            dec_pos_embed
            + blank_tokens
            + self.state_net(state.view(bs * time_seq, -1))
            .view(bs, time_seq, -1)[:, :, None, :]
            .repeat(1, 1, self.n_joints, 1)
        )
        tokens_in = torch.cat([encoder_out, self.encoderMLP(state).unsqueeze(-2), tokens_in], -2)  # (B, T, s+1, E)

        decoder_out, _, _ = self.decoder(
            tokens_in, None, decoder_pos_embed=None, encoder_pos_embed=None
        )  # (B, T, n, D)

        # Get delta joint actions
        joint_deltas = self.action_net(decoder_out[:, :, : self.n_joints]).squeeze(-1)  # (B, T, n)

        return joint_deltas

    def compute_loss(self, obs, actions):
        """
        Compute supervised learning loss for training.

        Applies random camera masking if enabled, runs forward pass,
        and computes MSE loss between predicted and target actions.

        Args:
            obs: Observation dictionary with state and images
            actions: Target actions tensor

        Returns:
            Dictionary containing:
            - 'mse_loss': Mean squared error loss value
        """
        state, images = obs["state"], obs["images"]

        if len(images.shape) == 5:
            state = state.unsqueeze(1)
            images = images.unsqueeze(1)

        bs, time_seq, num_cameras, c, h, w = images.shape  # (B, num_cam, C, H, W)

        # Randomly zero out sequences of images using vectorized operations
        if self.random_mask_cameras:
            seq_lens = torch.randint(1, (time_seq // 2) if time_seq > 2 else 1 + 1, (bs,))
            start_indices = torch.randint(1, max(time_seq - seq_lens.max(), 2), (bs,))
            mask = torch.ones((bs, time_seq, num_cameras, c, h, w), device=images.device)
            for i in range(bs):
                mask[i, start_indices[i] : start_indices[i] + seq_lens[i]] = 0
            images = images * mask

        joint_deltas = self.forward_batch({"state": state, "images": images})

        mse_loss = F.mse_loss(joint_deltas.squeeze(), actions.squeeze(), reduction="none")
        mse_mask = torch.logical_and(obs["expert_mask"], ~obs["action_is_pad"]) if "expert_mask" in obs else ~obs["action_is_pad"]

        return {"mse_loss": mse_loss[mse_mask].mean()}

    def _predict(self, obs: Dict[str, Tensor]) -> Tuple[Tensor, Union[Tuple[Tensor, Tensor], Tuple[None, None]]]:
        # Internal prediction method for compatibility (not implemented)
        pass

    def reset(self):
        """
        Reset internal memory and counters.
        Called at episode boundaries or when memory needs to be cleared.
        Initializes all internal state variables for fresh episode.

        Args:
            dones: Episode termination flag per each environment (not implemented)
        """
        self.past_state = deque(maxlen=self.action_horizon - 1)
        self.past_img = deque(maxlen=self.action_horizon - 1)
        self.memory = None
        self.memory_mask = None
        self.counter = 0
        self.skip = 1  # do not skip steps
        self.masking_counter = 0
        self.masking_duration = 0
        self.is_masking = False

    @torch.no_grad()
    def predict(self, obs: Dict[str, Tensor]) -> torch.Tensor:
        """
        Predict actions for single timestep with memory management.
        Inference method that maintains internal memory state with sliding window mechanism.

        Args:
            obs: Observation dictionary containing:
                - 'state': Current proprioceptive state [B, state_dim]
                - 'images': Current camera images [B, num_cameras, C, H, W]

        Returns:
            joint_deltas: Predicted joint action deltas [B, n_joints]
        """
        # Switch to eval mode (this affects batch norm / dropout)
        mode = self.training
        self.set_training_mode(False)

        # Memory management
        if not hasattr(self, "memory"):
            self.reset()

        self.counter += 1

        state, images = obs["state"], obs["images"]

        if not self.is_masking and torch.rand(1).item() < self.mask_probability:
            self.is_masking = True
            self.masking_duration = torch.randint(self.min_mask_duration, self.max_mask_duration + 1, (1,)).item()
            self.masking_counter = 0

        if self.is_masking:
            self.masking_counter += 1
            images = torch.zeros_like(images)
            if self.masking_counter >= self.masking_duration:
                self.is_masking = False

        # Call forward with current observation only, using stored memory from previous calls
        joint_deltas, new_memory, new_memory_mask = self.forward(
            {"state": state, "images": images}, self.memory, self.memory_mask
        )

        # Sliding window on the memory: we truncate the past up to the horizon
        if self.counter > self.action_horizon:
            # to apply masking dynamically (without specifying the number tokens), we split by the number action_horizon+1 in the token sequence dimension, remove the first element and cat again the list
            new_memory = [
                torch.cat(m.chunk(self.action_horizon + 1, 2)[-self.action_horizon :], 2) if i >= 1 else m
                for i, m in enumerate(new_memory)
            ]
            new_memory_mask = [
                torch.cat(new_memory_mask[0].chunk(self.action_horizon + 1, 2)[-self.action_horizon :], 2),
                torch.cat(
                    torch.cat(new_memory_mask[1].chunk(self.action_horizon + 1, 1)[-self.action_horizon :], 1).chunk(
                        self.action_horizon + 1, 2
                    )[-self.action_horizon :],
                    2,
                ),
            ]

        # Process memory outputs
        self.memory = torch.stack(pad_tensors(new_memory), 2) if len(new_memory) else None
        self.memory_mask = torch.stack(pad_tensors(new_memory_mask), 1) if len(new_memory_mask) else None

        self.set_training_mode(mode)

        return joint_deltas

    @torch.no_grad()
    def predict_seq(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict actions using batched sequential processing.
        Inference method that maintains a queue of past observations and recomputes the entire sequence each time.
        Useful for certain evaluation scenarios.
        Note: This is a naive/not efficient implementation

        Args:
            obs: Observation dictionary containing current timestep data

        Returns:
            joint_deltas: Predicted joint actions for current timestep [B, n_joints]
        """
        # Switch to eval mode
        mode = self.training
        self.set_training_mode(False)

        # Queue management
        if not hasattr(self, "past_state"):
            self.reset()

        self.counter += 1

        state, images = obs["state"], obs["images"]

        if len(images.shape) == 5:
            state = state.unsqueeze(1)
            images = images.unsqueeze(1)

        # Handle masking logic
        if not self.is_masking and torch.rand(1).item() < self.mask_probability:
            self.is_masking = True
            self.masking_duration = torch.randint(self.min_mask_duration, self.max_mask_duration + 1, (1,)).item()
            self.masking_counter = 0

        if self.is_masking:
            self.masking_counter += 1
            images = torch.zeros_like(images)
            if self.masking_counter >= self.masking_duration:
                self.is_masking = False

        state_seq = torch.cat(list(self.past_state) + [state.float()], dim=1)
        images_seq = torch.cat(list(self.past_img) + [images], dim=1)

        if self.counter % self.skip == 0:
            self.past_state.append(state.float())
            self.past_img.append(images)

        joint_deltas = self.forward_batch({"state": state_seq, "images": images_seq})

        self.set_training_mode(mode)

        return joint_deltas[:, -1]
