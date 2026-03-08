import torch
import torch.nn as nn

from algos.arch.modules.nn_utils import rope_fn  # noqa: F401,F403
# from common.ablation_test import create_attention_summary_plot

class MultiHeadAttention(nn.Module):
    def __init__(self, query_dim, kv_dim, num_heads, seq_projection=False, normalization=None, head_size=None):
        """
        Arguments:
            query_dim {int} -- Size of the query embedding dimension
            kv_dim {int} -- Size of the key/value embedding dimension
            num_heads {int} -- Number of attention heads
            seq_projection {bool} -- Whether to use sequence projection (default: False)
            normalization {str} -- Normalization type for attention (default: None)
            head_size {int} -- Optional size of each head. If None, calculated from query_dim.
        """
        super().__init__()
        self.seq_projection = seq_projection
        self.query_dim = query_dim
        self.kv_dim = kv_dim
        self.num_heads = num_heads
        self.head_size = head_size if head_size is not None else query_dim // num_heads
        self.normalization = normalization
        self.past_dependency_temp = nn.Parameter(torch.ones(1))

        assert (
            self.head_size * num_heads == query_dim
        ), "Embedding dimension needs to be divisible by the number of heads"

        self.to_q = nn.Linear(query_dim, num_heads * self.head_size, bias=False)
        self.to_k = nn.Linear(kv_dim, num_heads * self.head_size, bias=False)
        self.to_s = nn.Linear(kv_dim, num_heads * self.head_size, bias=False)
        self.to_v = nn.Linear(kv_dim, num_heads * self.head_size, bias=False)
        self.to_out = nn.Linear(num_heads * self.head_size, query_dim)
        self.time_mlp = nn.Linear(1, num_heads * self.head_size)
        self.analysis = False

    def forward(self, query, keys, values, attn_mask=None, qkv_cache=None, positions=None):
        """
        The forward pass of the multi head attention layer.

        Arguments:
            query {torch.tensor} -- Queries in shape of (N, L, D)
            keys {torch.tensor} -- Keys in shape of (N, L, D)
            values {torch.tensor} -- Value in shape of (N, L, D)
            attn_mask {torch.tensor} -- Attention mask in shape of (N, L, L) (default: None)
            qkv_cache {tuple} -- Cached query, key, value, state tensors (default: None)
            positions {torch.tensor} -- Positional information (default: None)

        Returns:
            torch.tensor -- Output in same shape as query
            tuple -- Updated cache (query, keys, values, state)
        """

        query = self.to_q(query)  # (N, query_len, heads * heads_dim)
        state = self.to_s(keys)  # (N, past_len, heads * head_dim)
        keys = self.to_k(keys)  # (N, key_len, heads * head_dim)
        values = self.to_v(values)  # (N, value_len, heads * head_dim)

        assert (
            qkv_cache is None or len(query.shape) == 3
        ), "Inputs with time sequence dimension are not compatible with cache"

        # Get the number of training examples and sequence lengths
        q_shape = query.shape
        extra_dim = int(len(q_shape) != 3)
        bs, time_seq, query_len, key_len, value_len = (
            q_shape[0],
            q_shape[1] if extra_dim else 1,
            q_shape[1 + extra_dim],
            keys.shape[1 + extra_dim],
            values.shape[1 + extra_dim],
        )
        # Split the embedding into self.num_heads different pieces
        query = query.reshape(bs, time_seq * query_len, self.num_heads, self.head_size)
        keys = keys.reshape(bs, time_seq * key_len, self.num_heads, self.head_size)
        values = values.reshape(bs, time_seq * value_len, self.num_heads, self.head_size)
        state = state.reshape(bs, time_seq * key_len, self.num_heads, self.head_size)
        assert key_len == value_len, "Key and value are supposed to have same lengths i.e. that's a bug"

        # Concat cache if provided
        if qkv_cache is not None:
            cache_q, cache_k, cache_v, cache_s = qkv_cache

            if self.seq_projection:
                query = torch.cat([cache_q, query], dim=1)
            keys = torch.cat([cache_k, keys], dim=1)
            values = torch.cat([cache_v, values], dim=1)
            state = torch.cat([cache_s, state], dim=1)

        # Add relative positional embeddings
        if not self.seq_projection:
            torch.use_deterministic_algorithms(False)
            pos_q = (attn_mask.max(2)[0].flip(1).cumsum(1).flip(1) - 1) // query_len
            pos_k = (attn_mask.max(1)[0].flip(1).cumsum(1).flip(1) - 1) // key_len
            torch.use_deterministic_algorithms(True)
            query_pe = query + self.time_mlp(pos_q.view(-1, 1)).view(bs, -1, self.num_heads, self.head_size)
            # query_pe = rope_fn(query, pos_q)
            keys_pe = keys + self.time_mlp(pos_k.view(-1, 1)).view(bs, -1, self.num_heads, self.head_size)
            # keys_pe = rope_fn(keys, pos_k)
            query, keys = query_pe, keys_pe

        # Einsum does matrix mult. for query*keys for each training example
        scores = torch.einsum("nqhd,nkhd->nhqk", [query, keys])

        # Mask padded indices so their attention weights become 0
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask.unsqueeze(1) == 0, float("-1e20"))  # -inf causes NaN

        if self.seq_projection:  # and query.size(1)!=query_len:
            final_scores = scores  # renaming
            attn_out = []

            for t in reversed(range(0, time_seq)):
                cache_q_len, current_q_len, cache_k_len, current_k_len = (
                    query.size(1) - ((time_seq - t) * query_len),
                    query_len,
                    keys.size(1) - ((time_seq - t) * key_len),
                    key_len,
                )
                cache_scores = final_scores[:, :, :cache_q_len, :cache_k_len]  # (N, heads, cache_q_len, cache_k_len)
                cache_mask = attn_mask[:, :cache_q_len, :cache_k_len]  # (N, cache_q_len, cache_k_len)

                # 1. VALUES CORRECTIONS

                current_values = values[:, cache_k_len : cache_k_len + current_k_len]

                # 2. IN-SEQUENCE COMPUTATION OF RELATION BETWEEN STATES

                # Dot product past-present (assumes the role of transition matrix) with relative positional embedding added
                torch.use_deterministic_algorithms(False)
                pos = (attn_mask.max(1)[0].flip(1)[:, : cache_k_len + current_k_len].cumsum(1).flip(1) - 1) // key_len
                torch.use_deterministic_algorithms(True)
                # state_pe = rope_fn(state[:, :cache_k_len+current_k_len], pos)
                state_pe = state[:, : cache_k_len + current_k_len] + self.time_mlp(pos.view(-1, 1)).view(
                    bs, -1, self.num_heads, self.head_size
                )
                cache_s, s = (
                    state_pe[:, : cache_k_len + current_k_len],
                    state_pe[:, cache_k_len : cache_k_len + current_k_len],
                )
                past_dependency = torch.einsum("nchd,nkhd->nhck", cache_s, s)

                # 3. SCORES SCALING
                # if self.analysis and t==15:
                #     create_attention_summary_plot(past_dependency.permute(0,1,3,2).cpu().numpy(), save=True, show=False)
                # No scaling
                scaled_cache_scores = cache_scores

                # replace the scores for current action wrt past states, with the scaled scores of past actions wrt past states (and cut as past action are not anymore used)
                scores = final_scores[:, :, cache_q_len : cache_q_len + current_q_len, : cache_k_len + current_k_len]
                for i in range(
                    scaled_cache_scores.size(2) // current_q_len
                ):  # higher bound in the number of cycle as probably the sequence of key-tokens ends much earlier
                    q_start = -(
                        (i + 1) * current_q_len
                    )  # we start from the end because it can be that the lasts are truncated
                    q_end = -(i * current_q_len)
                    k_start = torch.nonzero(
                        cache_mask.max(0)[0][q_start]
                    ).min()  # count in mask cache considering the first query row of the queries block  # note this breaks the assumption of varying state sizes
                    k_end = torch.nonzero(cache_mask.max(0)[0][q_start]).max() + 1
                    scaled_cache_scores_slice = scaled_cache_scores[
                        :, :, q_start : q_end if q_end != 0 else None, k_start:k_end
                    ]
                    scores = torch.cat(
                        [scores[:, :, :, :k_start], scaled_cache_scores_slice, scores[:, :, :, k_end:]], dim=-1
                    )
                    if k_start == 0:
                        break

                if self.normalization == "learned":
                    past_dependency_scaled = past_dependency / self.past_dependency_temp
                    current_scores = torch.einsum(
                        "nhqc,nhck->nhqk", (scores / (self.head_size**0.5)), past_dependency_scaled
                    )
                    current_attention = torch.softmax(current_scores / (max(1, cache_k_len) ** 0.5), dim=3)
                elif self.normalization == "math":
                    current_scores = torch.einsum("nhqc,nhck->nhqk", scores, past_dependency)
                    current_attention = torch.softmax(
                        current_scores / ((self.head_size * self.head_size * max(1, cache_k_len)) ** 0.5), dim=3
                    )

                attn_out.insert(0, torch.einsum("nhqv,nvhd->nqhd", [current_attention, current_values]))

            attn_out = torch.cat(attn_out, 1).reshape(q_shape)
        else:
            # if self.analysis and time_seq==16:
            #     create_attention_summary_plot(scores[:,:,-41:].cpu().numpy(), save=True, show=False)
            # Normalize scores values and apply softmax wo retrieve the attention scores
            attention = torch.softmax(scores / (self.head_size**0.5), dim=3)
            attn_out = torch.einsum("nhqv,nvhd->nqhd", [attention, values]).reshape(q_shape)

        out = self.to_out(attn_out)

        return out, (query, keys, values, state)  # pre PosEmb cache
