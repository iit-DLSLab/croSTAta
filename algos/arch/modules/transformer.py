from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from algos.arch.modules.nn_utils import get_activation_mod
from algos.arch.modules.st_attention import MultiHeadAttention


class EncoderCNN(nn.Module):
    """
    CNN for extracting visual features from 94x94 RGB robot camera images.
    """

    def __init__(self, d_model=512, num_patches=16):  # 4x4 = 16 patches
        super().__init__()
        self.d_model = d_model
        self.out_features = d_model
        self.num_patches = num_patches

        # CNN backbone for feature extraction
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)  # 94x94 -> 47x47
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)  # 47x47 -> 24x24
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)  # 24x24 -> 12x12
        self.bn3 = nn.BatchNorm2d(256)

        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1)  # 12x12 -> 6x6
        self.bn4 = nn.BatchNorm2d(512)

        # Additional conv layer for more feature extraction before pooling
        self.conv5 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)  # 6x6 -> 6x6
        self.bn5 = nn.BatchNorm2d(512)

        # Adaptive pooling to get 4x4 patches
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))  # -> 4x4 = 16 patches

        # Project to transformer dimension
        self.feature_proj = nn.Linear(512, d_model)

        # Positional embeddings for spatial awareness
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches, d_model))
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        """
        Args:
            x: (batch_size, 3, 94, 94) RGB images
        Returns:
            features: (batch_size, 16, d_model) for cross-attention
        """
        # CNN feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))

        # Ensure consistent spatial dimensions
        x = F.interpolate(x, size=(4, 4), mode="bilinear", align_corners=False)  # (batch, 512, 4, 4)

        # Flatten spatial dimensions for transformer
        x = x.flatten(2).transpose(1, 2)  # (batch_size, 16, 512)

        # Project to transformer dimension
        x = self.feature_proj(x)  # (batch_size, 16, d_model)

        # Add positional embeddings
        x = x + self.pos_embedding

        return self.dropout(x)


class EncoderMLP(nn.Module):
    """
    Compact MLP encoder that takes raw input features and outputs encoded representations.
    Transforms input data into a higher-dimensional feature space for downstream processing.
    """

    def __init__(self, input_dim=2, feature_dim=512, hidden_dims=[128, 256]):
        super().__init__()
        self.input_dim = input_dim
        self.out_features = feature_dim

        # Build MLP layers
        layers = []
        prev_dim = input_dim
        layers.extend([nn.LayerNorm(prev_dim)])
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(prev_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.1)])
            prev_dim = hidden_dim
        # Final output layer
        layers.append(nn.Linear(prev_dim, self.out_features))

        self.mlp = nn.Sequential(*layers)

    def forward(self, input_features):
        """
        Args:
            input_features: (batch_size, input_dim) raw input data
        Returns:
            encoded_features: (batch_size, feature_dim) encoded representations
        """
        encoded_features = self.mlp(input_features)

        return encoded_features


class Decoder(nn.Module):
    def __init__(
        self,
        dim_model,
        cross_dim_model,
        n_decoder_layers,
        n_decoder_heads,
        decoder_ff_act,
        pre_norm,
        dropout,
        use_rmsnorm,
        sa_flag,
        ca_flag,
        sta_flag,
        sta_residual,
        sta_norm,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    dim_model=dim_model,
                    cross_dim_model=cross_dim_model,
                    n_heads=n_decoder_heads,
                    dim_ff=dim_model * 4,
                    ff_act=decoder_ff_act,
                    pre_norm=pre_norm,
                    dropout=dropout,
                    sta_flag=sta_flag,
                    sta_residual=sta_residual,
                    sta_norm=sta_norm,
                    use_rmsnorm=use_rmsnorm,
                )
                for _ in range(n_decoder_layers)
            ]
        )
        self.norm = nn.LayerNorm(dim_model) if pre_norm else nn.Identity()
        self.sa_flag = sa_flag
        self.ca_flag = ca_flag
        self.sta_flag = sta_flag

    def _process_cached_temporal_seq(
        self, attn_cache: Tensor, mask_cache: Tensor, attn_mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """
        Process cached temporal sequence by unpadding attention caches and creating new attention masks.
        Similar to _process_batched_temporal_seq but works with cached attention states for efficient inference.
        For self-attention: creates diagonal blocks where each token block attends to corresponding past blocks
        For cross-attention: handles the cache and mask concatenation for cross-modal attention

        Args:
            attn_cache: Cached attention states from previous timesteps
            mask_cache: Cached attention masks from previous timesteps
            attn_mask: New attention mask for current timestep

        Returns:
            Tuple of (unpadded_attn_cache, new_attn_mask) with processed cache and updated masks
        """
        self_mask_cache, cross_mask_cache = (c.squeeze(1) for c in mask_cache.chunk(2, 1))
        if self.sa_flag and self.ca_flag:
            self_qkv_cache, cross_qkv_cache = ([_c.squeeze(2) for _c in c.split(1, 2)] for c in attn_cache.chunk(2, 2))
        elif self.sa_flag:
            self_qkv_cache = [c.squeeze(2) for c in attn_cache.split(1, 2)]
        elif self.ca_flag:
            cross_qkv_cache = [c.squeeze(2) for c in attn_cache.split(1, 2)]

        unpadded_attn_cache, new_attn_mask = [], []
        num_envs = attn_mask[0].size(0)

        # sum over num_envs and either x or y dimension of tokens
        self_mask_sum_q = torch.nonzero(self_mask_cache.sum(dim=(0, 2)))  # [max_cache_q_tokens]
        self_mask_sum_kv = torch.nonzero(self_mask_cache.sum(dim=(0, 1)))  # [max_cache_kv_tokens]
        cross_mask_sum_q = torch.nonzero(cross_mask_cache.sum(dim=(0, 2)))  # [max_cache_q_tokens]
        cross_mask_sum_kv = torch.nonzero(cross_mask_cache.sum(dim=(0, 1)))  # [max_cache_kv_tokens]

        # find the last non-zero position being the maximum token length in the batch as the remaining is padding, then trim both cache and mask and append the new mask to the cache
        if self.sa_flag and len(self_mask_sum_q):
            self_q_len, self_kv_len = self_mask_cache.size(1) - torch.min(self_mask_sum_q), self_mask_cache.size(
                2
            ) - torch.min(
                self_mask_sum_kv
            )  # cache tokens length
            unpadded_attn_cache.append(
                tuple([self_qkv_cache[0][:, :, -self_q_len:]] + [c[:, :, -self_kv_len:] for c in self_qkv_cache[1:]])
            )
            unpadded_self_mask_cache = self_mask_cache[:, -self_q_len:, -self_kv_len:]
            # new self attn mask [(diagonals to attend the cached corresponding past joints), 1]
            # assert unpadded_self_mask_cache.size(2) % attn_mask[0].size(1) == 0, "The self-attention cache allegedly contains blocks of n_joints but is not divisible by n_joints (the attention diagonal breaks if this is not true)"
            new_self_attn_mask = torch.zeros(
                num_envs,
                attn_mask[0].size(1),
                unpadded_self_mask_cache.size(2) + attn_mask[0].size(2),
                device=attn_mask[0].device,
            )

            if self.sa_flag and self.ca_flag:
                row_indices = torch.arange(attn_mask[0].size(1), device=attn_mask[0].device)
                col_indices = torch.arange(unpadded_self_mask_cache.size(2), device=attn_mask[0].device)
                offset = unpadded_self_mask_cache.size(2) % attn_mask[0].size(1)
                diag_attn = (offset + col_indices.unsqueeze(0)) % attn_mask[0].size(1) == row_indices.unsqueeze(1)
                new_self_attn_mask[:, :, : unpadded_self_mask_cache.size(2)] = torch.logical_and(
                    diag_attn.unsqueeze(0).expand(num_envs, -1, -1).float().clone(), unpadded_self_mask_cache
                )
                new_self_attn_mask[:, :, -attn_mask[0].size(1) :] = attn_mask[0]
            else:
                new_self_attn_mask[:, : unpadded_self_mask_cache.size(1), : unpadded_self_mask_cache.size(2)] = (
                    unpadded_self_mask_cache
                )
                new_self_attn_mask[:, :, -attn_mask[0].size(1) :] = attn_mask[0]
                if self.sa_flag:
                    new_self_attn_mask[:, :, -attn_mask[0].size(1) :] = 1
            new_attn_mask.append(new_self_attn_mask)
        else:
            unpadded_attn_cache.append(None)
            new_attn_mask.append(attn_mask[0])

        if self.ca_flag and len(cross_mask_sum_q):
            cross_q_len, cross_kv_len = cross_mask_cache.size(1) - torch.min(cross_mask_sum_q), cross_mask_cache.size(
                2
            ) - torch.min(
                cross_mask_sum_kv
            )  # cache tokens length
            unpadded_attn_cache.append(
                tuple(
                    [cross_qkv_cache[0][:, :, -cross_q_len:]] + [c[:, :, -cross_kv_len:] for c in cross_qkv_cache[1:]]
                )
            )
            unpadded_cross_mask_cache = cross_mask_cache[:, -cross_q_len:, -cross_kv_len:]
            # new cross attn mask [[1,0,0],[0,1,0],[0,0,1]]
            new_cross_attn_mask = torch.zeros(
                num_envs,
                (unpadded_cross_mask_cache.size(1) if self.sta_flag else 0) + attn_mask[1].size(1),
                unpadded_cross_mask_cache.size(2) + attn_mask[1].size(2),
                device=attn_mask[1].device,
            )

            new_cross_attn_mask[:, : unpadded_cross_mask_cache.size(1), : unpadded_cross_mask_cache.size(2)] = (
                unpadded_cross_mask_cache
            )
            new_cross_attn_mask[:, -attn_mask[1].size(1) :, -attn_mask[1].size(2) :] = attn_mask[1]
            if self.ca_flag and not self.sta_flag:
                new_cross_attn_mask[:, -attn_mask[1].size(1) :, :] = 1
            new_attn_mask.append(new_cross_attn_mask)
        else:
            unpadded_attn_cache.append(None)
            new_attn_mask.append(attn_mask[1])

        return unpadded_attn_cache, new_attn_mask

    def _process_batched_temporal_seq(
        self, mask_cache: Tuple[Tensor, Tensor], new_attn_mask: Tuple[Tensor, Tensor]
    ) -> Tuple[Tensor, Tensor]:
        """
        Iteratively expand attention masks by appending new_attn_mask to mask_cache.
        For self-attention: creates diagonal blocks where each token block attends to corresponding past blocks
        For cross-attention: simply appends the new mask to bottom-right

        Args:
            mask_cache: Tuple of (self_mask_cache, cross_mask_cache) from previous step
            new_attn_mask: Tuple of (new_self_mask, new_cross_mask) to append

        Returns:
            Updated mask_cache with new masks appended
        """
        self_mask_cache, cross_mask_cache = mask_cache
        new_self_mask, new_cross_mask = new_attn_mask

        num_envs = new_self_mask.size(0)

        # Process self-attention mask with diagonal pattern
        if self_mask_cache is not None:
            cache_q_len, cache_kv_len = self_mask_cache.size(1), self_mask_cache.size(2)
            new_q_len, new_kv_len = new_self_mask.size(1), new_self_mask.size(2)

            # Create expanded mask
            expanded_self_mask = torch.zeros(
                num_envs, cache_q_len + new_q_len, cache_kv_len + new_kv_len, device=self_mask_cache.device
            )
            expanded_self_mask[:, :cache_q_len, :cache_kv_len] = self_mask_cache
            expanded_self_mask[:, -new_q_len:, -new_kv_len:] = new_self_mask  # valid for all implementations

            if self.sa_flag and self.ca_flag:
                # Create diagonal attention pattern for new tokens to attend to corresponding past blocks
                # This allows each token in the new block to attend to its corresponding token in past blocks
                row_indices = torch.arange(new_q_len, device=self_mask_cache.device)
                col_indices = torch.arange(cache_kv_len, device=self_mask_cache.device)
                offset = cache_kv_len % new_q_len
                diag_pattern = (offset + col_indices.unsqueeze(0)) % new_q_len == row_indices.unsqueeze(1)
                expanded_self_mask[:, -new_q_len:, :cache_kv_len] = torch.logical_and(
                    diag_pattern.unsqueeze(0).expand(num_envs, -1, -1).float(),
                    torch.ones_like(expanded_self_mask[:, -new_q_len:, :cache_kv_len]),
                )
            elif self.sa_flag:
                expanded_self_mask[:, -new_q_len:, :] = 1  # full

            new_self_mask = expanded_self_mask

        # Process cross-attention mask - simple append
        if cross_mask_cache is not None:
            cache_q_len, cache_kv_len = cross_mask_cache.size(1), cross_mask_cache.size(2)
            new_q_len, new_kv_len = new_cross_mask.size(1), new_cross_mask.size(2)

            # Create expanded mask
            expanded_cross_mask = torch.zeros(
                num_envs, cache_q_len + new_q_len, cache_kv_len + new_kv_len, device=cross_mask_cache.device
            )
            expanded_cross_mask[:, :cache_q_len, :cache_kv_len] = cross_mask_cache
            expanded_cross_mask[:, -new_q_len:, -new_kv_len:] = new_cross_mask  # valid for all implementations

            if self.ca_flag and not self.sta_flag:
                expanded_cross_mask[:, -new_q_len:, :] = 1  # full

            new_cross_mask = expanded_cross_mask

        return new_self_mask, new_cross_mask

    def forward(
        self,
        x: Tensor,
        encoder_out: Tensor,
        decoder_pos_embed: Tensor | None = None,
        encoder_pos_embed: Tensor | None = None,
        attn_cache: Tensor | None = None,
        mask_cache: Tensor | None = None,
    ) -> Tensor:
        """
        Forward pass through the transformer decoder.
        Supports both sequential execution (with cache) and batched execution.

        Args:
            x: Decoder input tokens
                - Sequential: [B, seq_len, dim_model]
                - Batched: [B, time_seq, seq_len, dim_model]
            encoder_out: Encoder output features for cross-attention
                - Sequential: [B, enc_len, dim_model]
                - Batched: [B, time_seq, enc_len, dim_model]
            decoder_pos_embed: Positional embeddings for decoder tokens [seq_len, 1, dim_model]
            encoder_pos_embed: Positional embeddings for encoder tokens [enc_len, 1, dim_model]
            attn_cache: Cached attention states from previous timesteps (for sequential mode)
            mask_cache: Cached attention masks from previous timesteps (for sequential mode)

        Returns:
            For sequential mode: Tuple of (output, attn_cache, attn_mask)
                - output: [B, seq_len, dim_model]
                - attn_cache: Updated attention cache
                - attn_mask: Updated attention masks
            For batched mode: Tuple of (output, attn_cache, attn_mask)
                - output: [B, time_seq, seq_len, dim_model]
                - attn_cache: None (no caching in batch mode)
                - attn_mask: Attention masks for the sequence
        """
        if len(x.shape) == 3:  # sequential execution (cache+current)
            num_envs, x_len, _ = x.shape
            _, enc_len, _ = encoder_out.shape
            # prepare the attention mask
            attn_mask = torch.ones(num_envs, x_len, x_len, device=x.device), torch.ones(
                num_envs, x_len, enc_len, device=x.device
            )
            if attn_cache is not None:
                # un-pad + update of the attention mask with mask relative to cached values
                attn_cache, attn_mask = self._process_cached_temporal_seq(attn_cache, mask_cache, attn_mask)
            else:
                attn_cache = [None, None]

            new_attn_cache = []
            for i, layer in enumerate(self.layers):
                layer_qkv_cache = [[c[:, i] for c in c_type] if c_type is not None else None for c_type in attn_cache]
                x, layer_qkv_cache = layer(
                    x,
                    encoder_out,
                    decoder_pos_embed=decoder_pos_embed,
                    encoder_pos_embed=encoder_pos_embed,
                    attn_mask=attn_mask,
                    qkv_cache=layer_qkv_cache,
                )
                new_attn_cache.append(
                    [
                        c
                        for c_type in []
                        + ([layer_qkv_cache[0]] if self.sa_flag else [])
                        + ([layer_qkv_cache[1]] if self.ca_flag else [])
                        for c in c_type
                    ]
                )
            x = self.norm(x)
            # stack the cache per layer
            attn_cache = [
                torch.stack([new_attn_cache[i][c] for i in range(len(self.layers))], 1)
                for c in range(len(new_attn_cache[0]))
            ]

        else:  # batched execution (matrix)
            num_envs, time_seq, x_len, _ = x.shape
            _, time_seq, enc_len, _ = encoder_out.shape
            # prepare the attention mask
            attn_mask = torch.ones(num_envs, x_len, x_len, device=x.device), torch.ones(
                num_envs, x_len, enc_len, device=x.device
            )
            attn_cache = [None, None]
            for t in range(time_seq - 1):
                new_step_mask = (
                    torch.ones(num_envs, x_len, x_len, device=x.device),
                    torch.ones(num_envs, x_len, enc_len, device=x.device),
                )
                # Expand the mask cache with a new mask for each step
                attn_mask = self._process_batched_temporal_seq(attn_mask, new_step_mask)

            for i, layer in enumerate(self.layers):
                x, _ = layer(
                    x,
                    encoder_out,
                    decoder_pos_embed=decoder_pos_embed,
                    encoder_pos_embed=encoder_pos_embed,
                    attn_mask=attn_mask,
                    qkv_cache=attn_cache,
                )
            x = self.norm(x)

        return x, attn_cache, attn_mask


class DecoderLayer(nn.Module):

    def __init__(
        self,
        dim_model,
        cross_dim_model,
        n_heads,
        dim_ff,
        ff_act,
        pre_norm,
        dropout,
        sta_flag,
        sta_residual,
        sta_norm,
        use_rmsnorm,
    ):
        super().__init__()

        if sta_residual:
            print("WARNING: sta_residual is deprecated.")

        self.self_attn = MultiHeadAttention(dim_model, dim_model, n_heads, seq_projection=False)
        self.cross_attn = MultiHeadAttention(
            dim_model, cross_dim_model, n_heads, seq_projection=sta_flag, normalization=sta_norm
        )

        # Feed forward layers
        self.ffn = nn.Sequential(
            nn.Linear(dim_model, dim_ff), get_activation_mod(ff_act), nn.Dropout(dropout), nn.Linear(dim_ff, dim_model)
        )

        self.norm1 = (nn.RMSNorm if use_rmsnorm else nn.LayerNorm)(dim_model)
        self.norm2 = (nn.RMSNorm if use_rmsnorm else nn.LayerNorm)(dim_model)
        self.norm3 = (nn.RMSNorm if use_rmsnorm else nn.LayerNorm)(dim_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.pre_norm = pre_norm

    def maybe_add_pos_embed(self, tensor: Tensor, pos_embed: Tensor | None) -> Tensor:
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(
        self,
        x: Tensor,
        encoder_out: Tensor,
        decoder_pos_embed: Tensor | None = None,
        encoder_pos_embed: Tensor | None = None,
        attn_mask: Tensor | None = None,
        qkv_cache=None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Forward pass through a single decoder layer with self-attention and cross-attention.

        Args:
            x: Input decoder tokens [B, seq_len, dim_model] or [B, time_seq, seq_len, dim_model]
            encoder_out: Encoder output features for cross-attention [B, enc_len, cross_dim_model]
            decoder_pos_embed: Positional embeddings for decoder tokens [seq_len, 1, dim_model]
            encoder_pos_embed: Positional embeddings for encoder tokens [enc_len, 1, cross_dim_model]
            attn_mask: Tuple of (self_attn_mask, cross_attn_mask) attention masks
                - self_attn_mask: [B, seq_len, seq_len]
                - cross_attn_mask: [B, seq_len, enc_len]
            qkv_cache: Tuple of (self_qkv_cache, cross_qkv_cache) for cached attention states

        Returns:
            Tuple of (output, new_qkv_cache):
                - output: [B, seq_len, dim_model] or [B, time_seq, seq_len, dim_model]
                - new_qkv_cache: Tuple of updated (self_qkv_cache, cross_qkv_cache)
        """
        skip = x
        # Norm
        if self.pre_norm:
            x = self.norm1(x)
        # Cross atten + pos enc
        q, k, v = (
            self.maybe_add_pos_embed(x, decoder_pos_embed),
            self.maybe_add_pos_embed(encoder_out, encoder_pos_embed),
            encoder_out,
        )
        x, new_cross_qkv_cache = self.cross_attn(q, k, v, attn_mask=attn_mask[1], qkv_cache=qkv_cache[1])
        x = skip + self.dropout1(x)
        # Norm
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        # Self atten + pos enc
        q, k, v = self.maybe_add_pos_embed(x, decoder_pos_embed), self.maybe_add_pos_embed(x, decoder_pos_embed), x
        x, new_self_qkv_cache = self.self_attn(q, k, v, attn_mask=attn_mask[0], qkv_cache=qkv_cache[0])
        x = skip + self.dropout2(x)
        # Norm
        if self.pre_norm:
            skip = x
            x = self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x
        # FFN
        x = self.ffn(x)
        x = skip + self.dropout3(x)
        # Norm
        if not self.pre_norm:
            x = self.norm3(x)

        return x, (new_self_qkv_cache, new_cross_qkv_cache)
