"""CNN-tokenized Multi-Agent Transformer policy for MAPF."""

# The transformer encoder, causal decoder, and fixed-order autoregressive
# factorization are adapted from the Multi-Agent Transformer (MAT) architecture:
# https://github.com/PKU-MARL/Multi-Agent-Transformer

import math

import torch
from torch import nn
from torch.distributions import Categorical

from lifelong_mapf.learning.policy_api import TorchPolicyStep


def _linear(layer: nn.Linear, gain: float = 0.01) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)
    return layer


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, causal: bool = False) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("model_dim must be divisible by num_heads")
        self.heads, self.causal = heads, causal
        self.key = _linear(nn.Linear(dim, dim))
        self.query = _linear(nn.Linear(dim, dim))
        self.value = _linear(nn.Linear(dim, dim))
        self.proj = _linear(nn.Linear(dim, dim))

    def _split(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, _, dim = tensor.shape
        head_dim = dim // self.heads
        return tensor.view(batch, -1, self.heads, head_dim).transpose(1, 2)

    def forward(self, key: torch.Tensor, value: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        batch, length, dim = query.shape
        head_dim = dim // self.heads
        keys = self._split(self.key(key))
        queries = self._split(self.query(query))
        values = self._split(self.value(value))
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(head_dim)
        if self.causal:
            q_len, k_len = scores.shape[-2:]
            mask = torch.tril(torch.ones(q_len, k_len, device=scores.device, dtype=torch.bool))
            scores = scores.masked_fill(~mask, -torch.inf)
        weights = scores.softmax(dim=-1)
        output = (weights @ values).transpose(1, 2).reshape(batch, length, dim)
        return self.proj(output)

    def forward_cached_step(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        query: torch.Tensor,
        key_cache: torch.Tensor | None,
        value_cache: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate one causal position using the cached key/value prefix.

        The cache contains exactly the keys and values allowed by the causal
        mask at this position, so no explicit mask is needed here.
        """
        if query.shape[1] != 1 or key.shape[1] != 1 or value.shape[1] != 1:
            raise ValueError("cached attention expects one query, key, and value position")
        batch, length, dim = query.shape
        head_dim = dim // self.heads
        current_keys = self._split(self.key(key))
        current_values = self._split(self.value(value))
        keys = current_keys if key_cache is None else torch.cat((key_cache, current_keys), dim=2)
        values = current_values if value_cache is None else torch.cat((value_cache, current_values), dim=2)
        queries = self._split(self.query(query))
        scores = queries @ keys.transpose(-2, -1) / math.sqrt(head_dim)
        weights = scores.softmax(dim=-1)
        output = (weights @ values).transpose(1, 2).reshape(batch, length, dim)
        return self.proj(output), keys, values


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = Attention(dim, heads)
        self.mlp = nn.Sequential(_linear(nn.Linear(dim, dim), nn.init.calculate_gain("relu")), nn.GELU(), _linear(nn.Linear(dim, dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.attention(x, x, x))
        return self.norm2(x + self.mlp(x))


class DecoderBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.self_attention = Attention(dim, heads, causal=True)
        self.cross_attention = Attention(dim, heads, causal=True)
        self.mlp = nn.Sequential(_linear(nn.Linear(dim, dim), nn.init.calculate_gain("relu")), nn.GELU(), _linear(nn.Linear(dim, dim)))

    def forward(self, action_tokens: torch.Tensor, agent_tokens: torch.Tensor) -> torch.Tensor:
        action_tokens = self.norm1(action_tokens + self.self_attention(action_tokens, action_tokens, action_tokens))
        x = self.norm2(agent_tokens + self.cross_attention(action_tokens, action_tokens, agent_tokens))
        return self.norm3(x + self.mlp(x))

    def forward_cached_step(
        self,
        action_token: torch.Tensor,
        agent_token: torch.Tensor,
        cache: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        """Run one decoder position with causal attention caches."""
        self_keys, self_values, cross_keys, cross_values = cache
        self_output, self_keys, self_values = self.self_attention.forward_cached_step(
            action_token, action_token, action_token, self_keys, self_values
        )
        action_token = self.norm1(action_token + self_output)
        cross_output, cross_keys, cross_values = self.cross_attention.forward_cached_step(
            action_token, action_token, agent_token, cross_keys, cross_values
        )
        x = self.norm2(agent_token + cross_output)
        return self.norm3(x + self.mlp(x)), (
            self_keys,
            self_values,
            cross_keys,
            cross_values,
        )


class DeterministicAdaptiveAvgPool2d(nn.Module):
    """Adaptive average pooling expressed as a deterministic linear map.

    PyTorch's adaptive-average-pooling CUDA backward is nondeterministic. The
    adaptive bin definitions are fixed once the input and output sizes are
    known, so the same averages can instead be represented by a non-trainable
    pooling matrix and evaluated with a deterministic matrix multiplication.
    """

    def __init__(
        self,
        input_size: tuple[int, int],
        output_size: tuple[int, int],
    ) -> None:
        super().__init__()
        input_height, input_width = map(int, input_size)
        output_height, output_width = map(int, output_size)
        if min(
            input_height,
            input_width,
            output_height,
            output_width,
        ) <= 0:
            raise ValueError("pooling dimensions must be positive")
        self.input_size = (input_height, input_width)
        self.output_size = (output_height, output_width)
        self.register_buffer(
            "pooling_matrix",
            self._make_pooling_matrix(),
            persistent=False,
        )

    def _make_pooling_matrix(self) -> torch.Tensor:
        input_height, input_width = self.input_size
        output_height, output_width = self.output_size
        matrix = torch.zeros(
            output_height * output_width,
            input_height * input_width,
        )
        for output_row in range(output_height):
            row_start = output_row * input_height // output_height
            row_end = (
                (output_row + 1) * input_height
                + output_height
                - 1
            ) // output_height
            for output_col in range(output_width):
                col_start = output_col * input_width // output_width
                col_end = (
                    (output_col + 1) * input_width
                    + output_width
                    - 1
                ) // output_width
                area = (row_end - row_start) * (
                    col_end - col_start
                )
                output_index = (
                    output_row * output_width + output_col
                )
                for input_row in range(row_start, row_end):
                    start = input_row * input_width + col_start
                    matrix[
                        output_index,
                        start : start + col_end - col_start,
                    ] = 1.0 / area
        return matrix

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if tuple(tensor.shape[-2:]) != self.input_size:
            raise ValueError(
                "pooling input has spatial shape "
                f"{tuple(tensor.shape[-2:])}, expected {self.input_size}"
            )
        pooled = torch.nn.functional.linear(
            tensor.flatten(start_dim=-2),
            self.pooling_matrix,
        )
        return pooled.unflatten(-1, self.output_size)


class LocalGridEncoder(nn.Module):
    def __init__(
        self,
        channels: int,
        input_size: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            DeterministicAdaptiveAvgPool2d(
                (input_size, input_size),
                (3, 3),
            ),
            nn.Flatten(),
            _linear(nn.Linear(64 * 9, output_dim), nn.init.calculate_gain("relu")), nn.GELU(),
        )
        self.output_dim = output_dim

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        batch, agents = observations.shape[:2]
        return self.net(observations.flatten(0, 1)).view(batch, agents, self.output_dim)


class GlobalMapEncoder(nn.Module):
    def __init__(
        self,
        height: int,
        width: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            DeterministicAdaptiveAvgPool2d(
                (height, width),
                (3, 3),
            ),
            nn.Flatten(),
            _linear(nn.Linear(64 * 9, output_dim), nn.init.calculate_gain("relu")), nn.GELU(),
        )

    def forward(self, global_map: torch.Tensor) -> torch.Tensor:
        return self.net(global_map)


class MAPFEncoderPolicyBase(nn.Module):
    """Shared MAPF observation encoder and pooled critic for both actors."""

    def __init__(self, in_channels: int, height: int, width: int, model_dim: int = 96, num_blocks: int = 2, num_heads: int = 4, num_actions: int = 5, goal_dim: int = 16, local_grid_size: int = 9) -> None:
        super().__init__()
        self.num_actions, self.model_dim = int(num_actions), int(model_dim)
        self.local_encoder = LocalGridEncoder(
            in_channels,
            local_grid_size,
            model_dim,
        )
        self.goal_encoder = nn.Sequential(_linear(nn.Linear(2, goal_dim), nn.init.calculate_gain("relu")), nn.GELU(), _linear(nn.Linear(goal_dim, goal_dim), nn.init.calculate_gain("relu")), nn.GELU())
        self.agent_projection = _linear(nn.Linear(model_dim + goal_dim, model_dim), nn.init.calculate_gain("relu"))
        self.global_encoder = GlobalMapEncoder(
            height,
            width,
            model_dim,
        )
        self.encoder_norm = nn.LayerNorm(model_dim)
        self.encoder_blocks = nn.Sequential(*[EncoderBlock(model_dim, num_heads) for _ in range(num_blocks)])
        self.value_head = nn.Sequential(_linear(nn.Linear(model_dim, model_dim), nn.init.calculate_gain("relu")), nn.GELU(), nn.LayerNorm(model_dim), _linear(nn.Linear(model_dim, 1)))
        self.register_buffer("goal_scale", torch.tensor([max(width - 1, 1), max(height - 1, 1)], dtype=torch.float32), persistent=False)

    def _encode(self, obs: torch.Tensor, goal_coordinates: torch.Tensor, global_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local = self.local_encoder(obs)
        goals = self.goal_encoder(goal_coordinates.to(local.dtype) / self.goal_scale)
        agents = self.agent_projection(torch.cat((local, goals), dim=-1))
        global_token = self.global_encoder(global_map.to(local.dtype)).unsqueeze(1)
        encoded = self.encoder_blocks(self.encoder_norm(torch.cat((global_token, agents), dim=1)))
        return encoded[:, 1:], self.value_head(encoded[:, 0]).squeeze(-1)

    def _logits(self, agent_tokens: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        batch, agents = actions.shape
        shifted = torch.zeros(batch, agents, self.num_actions + 1, device=actions.device, dtype=agent_tokens.dtype)
        shifted[:, 0, 0] = 1.0
        if agents > 1:
            shifted[:, 1:, 1:] = torch.nn.functional.one_hot(actions[:, :-1], self.num_actions).to(agent_tokens.dtype)
        decoded = self.decoder_norm(self.action_encoder(shifted))
        for block in self.decoder_blocks:
            decoded = block(decoded, agent_tokens)
        return self.action_head(decoded)

    @staticmethod
    def _masked(logits: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        return logits.masked_fill(~action_mask.bool(), torch.finfo(logits.dtype).min)


class MATMAPFPolicy(MAPFEncoderPolicyBase):
    """MAPF shared encoder plus the autoregressive MAT action decoder."""

    def __init__(self, in_channels: int, height: int, width: int, model_dim: int = 96, num_blocks: int = 2, num_heads: int = 4, num_actions: int = 5, goal_dim: int = 16, local_grid_size: int = 9) -> None:
        super().__init__(
            in_channels,
            height,
            width,
            model_dim,
            num_blocks,
            num_heads,
            num_actions,
            goal_dim,
            local_grid_size,
        )
        self.action_encoder = nn.Sequential(_linear(nn.Linear(num_actions + 1, model_dim, bias=False), nn.init.calculate_gain("relu")), nn.GELU())
        self.decoder_norm = nn.LayerNorm(model_dim)
        self.decoder_blocks = nn.ModuleList([DecoderBlock(model_dim, num_heads) for _ in range(num_blocks)])
        self.action_head = nn.Sequential(_linear(nn.Linear(model_dim, model_dim), nn.init.calculate_gain("relu")), nn.GELU(), nn.LayerNorm(model_dim), _linear(nn.Linear(model_dim, num_actions)))

    def act(self, obs: torch.Tensor, action_mask: torch.Tensor, global_features: dict[str, torch.Tensor], deterministic: bool = False) -> TorchPolicyStep:
        agents, values = self._encode(obs, global_features["goal_coordinates"], global_features["global_map"])
        batch, count = obs.shape[:2]
        actions = torch.zeros(batch, count, device=obs.device, dtype=torch.long)
        log_probs = torch.zeros(batch, count, device=obs.device)
        action_token = torch.zeros(
            batch, 1, self.num_actions + 1, device=obs.device, dtype=agents.dtype
        )
        action_token[:, 0, 0] = 1.0
        caches: list[
            tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]
        ] = [(None, None, None, None) for _ in self.decoder_blocks]
        for index in range(count):
            decoded = self.decoder_norm(self.action_encoder(action_token))
            for block_index, block in enumerate(self.decoder_blocks):
                decoded, caches[block_index] = block.forward_cached_step(
                    decoded, agents[:, index : index + 1], caches[block_index]
                )
            logits = self._masked(self.action_head(decoded[:, 0]), action_mask[:, index])
            distribution = Categorical(logits=logits)
            action = logits.argmax(dim=-1) if deterministic else distribution.sample()
            actions[:, index], log_probs[:, index] = action, distribution.log_prob(action)
            if index + 1 < count:
                action_token = torch.zeros_like(action_token)
                action_token[:, 0, 1:] = torch.nn.functional.one_hot(
                    action, self.num_actions
                ).to(action_token.dtype)
        return TorchPolicyStep(actions=actions, log_probs=log_probs, values=values)

    def evaluate_actions(self, obs: torch.Tensor, action_mask: torch.Tensor, actions: torch.Tensor, global_features: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        agents, values = self._encode(obs, global_features["goal_coordinates"], global_features["global_map"])
        distribution = Categorical(logits=self._masked(self._logits(agents, actions.long()), action_mask))
        return distribution.log_prob(actions.long()), distribution.entropy(), values

    def get_values(self, obs: torch.Tensor, action_mask: torch.Tensor, global_features: dict[str, torch.Tensor]) -> torch.Tensor:
        del action_mask
        return self._encode(obs, global_features["goal_coordinates"], global_features["global_map"])[1]


class IndependentMATMAPFPolicy(MAPFEncoderPolicyBase):
    """MAPF MAT encoder with a state-conditionally independent actor.

    Agent tokens still exchange local observations and the global-map token in
    the encoder. The shared categorical head then produces every agent's
    logits in parallel, without conditioning on any sampled actions.
    """

    def __init__(self, in_channels: int, height: int, width: int, model_dim: int = 96, num_blocks: int = 2, num_heads: int = 4, num_actions: int = 5, goal_dim: int = 16, local_grid_size: int = 9) -> None:
        super().__init__(
            in_channels,
            height,
            width,
            model_dim,
            num_blocks,
            num_heads,
            num_actions,
            goal_dim,
            local_grid_size,
        )
        self.action_head = nn.Sequential(_linear(nn.Linear(model_dim, model_dim), nn.init.calculate_gain("relu")), nn.GELU(), nn.LayerNorm(model_dim), _linear(nn.Linear(model_dim, num_actions)))

    def _logits(self, agent_tokens: torch.Tensor) -> torch.Tensor:
        """Return independent logits from encoder tokens for all agents."""
        return self.action_head(agent_tokens)

    def act(self, obs: torch.Tensor, action_mask: torch.Tensor, global_features: dict[str, torch.Tensor], deterministic: bool = False) -> TorchPolicyStep:
        """Sample all independent actions simultaneously through the MAT API."""
        agents, values = self._encode(obs, global_features["goal_coordinates"], global_features["global_map"])
        masked_logits = self._masked(self._logits(agents), action_mask)
        distribution = Categorical(logits=masked_logits)
        actions = (
            masked_logits.argmax(dim=-1)
            if deterministic
            else distribution.sample()
        )
        return TorchPolicyStep(
            actions=actions,
            log_probs=distribution.log_prob(actions),
            values=values,
        )

    def evaluate_actions(self, obs: torch.Tensor, action_mask: torch.Tensor, actions: torch.Tensor, global_features: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate collected actions with the same trainer-facing API as MAT."""
        agents, values = self._encode(obs, global_features["goal_coordinates"], global_features["global_map"])
        distribution = Categorical(logits=self._masked(self._logits(agents), action_mask))
        return distribution.log_prob(actions.long()), distribution.entropy(), values

    def get_values(self, obs: torch.Tensor, action_mask: torch.Tensor, global_features: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the shared pooled-encoder critic value."""
        del action_mask
        return self._encode(obs, global_features["goal_coordinates"], global_features["global_map"])[1]
