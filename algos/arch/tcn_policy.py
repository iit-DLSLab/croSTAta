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

from algos.arch.modules.tcn import TCN


class TCNPolicy(BasePolicy):
    """
    Temporal Convolutional Network (TCN) based policy for robotics control tasks.

    This policy uses a TCN backbone architecture to predict robot joint actions
    based on visual observations (camera images) and proprioceptive state information.
    It processes sequential observations through temporal convolutions to capture
    temporal dependencies for accurate action prediction.

    The architecture consists of:
    - TCN backbone for processing visual and state sequences
    - Linear action head for joint action prediction

    Args:
        observation_space: Gymnasium observation space containing 'state' and 'images'
        action_space: Gymnasium action space for joint control
        lr_schedule: Learning rate schedule function
        dim_model: Hidden dimension size for the model (default: 512)
        tcn_channels: List of channel sizes for TCN layers (default: [256, 256, 512, 512])
        kernel_size: Convolutional kernel size for TCN (default: 3)
        dropout: Dropout rate (default: 0.1)
        final_ffn: Whether to include final feedforward network in TCN (default: False)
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
        dim_model: int = 512,
        tcn_channels: list = [256, 256, 512, 512],
        kernel_size: int = 3,
        dropout: float = 0.1,
        final_ffn: bool = False,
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
        self.dim_model = dim_model
        self.tcn_channels = tcn_channels
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.n_joints = action_space.shape[-1]
        self.action_horizon = action_horizon
        # vars for masked inference (robustness test)
        self.min_mask_duration = 2
        self.max_mask_duration = 15
        self.mask_probability = 0.0

        # TCN backbone network
        self.tcn_backbone = TCN(
            image_shape=observation_space["images"].shape,
            state_dim=observation_space["state"].shape[0],
            dim_model=dim_model,
            tcn_channels=tcn_channels,
            kernel_size=kernel_size,
            dropout=dropout,
            final_ffn=final_ffn,
        )

        # Action head - outputs action deltas
        self.action_net = nn.Linear(self.dim_model, self.n_joints)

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
        Initialize model weights.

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
        # bs, time_seq, num_cameras, c, h, w = images.shape  # (B, num_cam, C, H, W)

        tcn_features = self.tcn_backbone(images, state)  # (B, T, D)
        joint_deltas = self.action_net(tcn_features)  # (B, T, n)

        return joint_deltas

    def compute_loss(self, obs, actions):
        """
        Compute supervised learning loss for training.

        Runs forward pass and computes MSE loss between predicted and target actions.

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

        joint_deltas = self.forward_batch({"state": state, "images": images})

        mse_loss = F.mse_loss(joint_deltas, actions, reduction="none")
        mse_mask = (
            torch.logical_and(obs["expert_mask"], ~obs["action_is_pad"])
            if "expert_mask" in obs
            else ~obs["action_is_pad"]
        )

        return {"mse_loss": mse_loss[mse_mask].mean()}

    def _predict(self, obs: Dict[str, Tensor]) -> Tuple[Tensor, Union[Tuple[Tensor, Tensor], Tuple[None, None]]]:
        # Internal prediction method for compatibility (not implemented)
        pass

    def predict(self, obs: Dict[str, Tensor]) -> Tuple[Tensor, Union[Tuple[Tensor, Tensor], Tuple[None, None]]]:
        """
        Predict action for a single observation.
        This is used during inference/evaluation.
        """
        # with torch.no_grad():
        #     state, images = obs["state"], obs["images"]
        #
        #     if len(images.shape) == 5:
        #         images = images.unsqueeze(1)
        #     elif len(images.shape) == 4:
        #         images = images.unsqueeze(0).unsqueeze(1)  # Add batch and time dims
        #         state = state.unsqueeze(0).unsqueeze(1)
        #
        #     # Forward through TCN
        #     tcn_features = self.tcn_backbone(images, state)
        #     joint_deltas = self.action_net(tcn_features)
        #
        #     # Return the last timestep prediction
        #     return joint_deltas[:, -1], (None, None)

        return self.predict_batch(obs)

    def reset_memory(self, dones=None):
        self.past_state = deque(maxlen=self.action_horizon - 1)
        self.past_img = deque(maxlen=self.action_horizon - 1)
        self.counter = 0
        self.skip = 1  # do not skip steps
        self.masking_counter = 0
        self.masking_duration = 0
        self.is_masking = False

    @torch.no_grad()
    def predict_batch(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict actions using batched sequential processing.
        Inference method that maintains a queue of past observations and recomputes the entire sequence each time.
        Useful for certain evaluation scenarios.
        Note: This is a naive/not efficient implementation, but for LSTMs and TCNs (baselines) the delay is acceptable.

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
            self.reset_memory()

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
