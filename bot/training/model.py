"""
Value + policy network for Blotto Poker.

Architecture is a simple MLP with two output heads, sized to fit the
game's small state and action spaces. About 270K parameters total —
small enough that training takes minutes on CPU and forward pass takes
microseconds. The bot will run forward passes thousands of times per
ISMCTS decision; staying small is the key constraint.

The trunk uses LayerNorm after each Linear layer. This (a) stabilizes
training by keeping each layer's outputs in a controlled range so
downstream layers see consistent distributions, and (b) acts as a mild
implicit regularizer because each batch's normalization stats vary
slightly. Modern game-playing networks (AlphaZero, LC0, KataGo) use
BatchNorm for the same purpose; LayerNorm is the MLP-friendly
equivalent that doesn't depend on batch size and behaves identically
in train and inference. We deliberately do NOT use dropout — it's
mostly superseded by normalization layers in modern architectures
and interacts poorly with our continued-training (`--resume`) flow.

We deliberately do NOT use residual connections or attention either:

  1. The trunk is only 3 layers deep — residuals matter at 6+ layers.
  2. The bot loads these weights at runtime and does forward passes in
     handwritten TypeScript. Sticking to dense layers + LayerNorm +
     ReLU + tanh + softmax keeps the runtime small and avoids pulling
     in a JS-side ML framework.

If the network plateaus and you want more capacity, the first thing to
try is widening the hidden layers (256 → 512). Adding more layers is
typically less effective for games of this complexity.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encode import INPUT_DIM, ACTION_DIM


class BlottoNet(nn.Module):
    """Value + policy network.

    Inputs: float[B, input_dim]
    Outputs:
      value: float[B, 1]      in [-1, +1] via tanh
      policy_logits: float[B, ACTION_DIM]   (no softmax; loss handles it)

    `input_dim` is variant-specific (431 for classic, 447 for
    category-registry in v2 — see `encode.INPUT_DIM_BY_VARIANT`).
    It defaults to the classic v2 layout so older training scripts
    that don't yet pass it through still work unchanged. Loading a
    pre-v2 checkpoint (saved with input_dim=354/370) into the v2
    model will fail in the first Linear layer's shape check; that's
    intentional — silently feeding the wrong layout would silently
    corrupt outputs.

    Trunk layout: Linear → LayerNorm → ReLU, repeated 3 times. The
    LayerNorm is what's new vs. early versions of this codebase; if
    you're loading a legacy checkpoint without LN parameters,
    `model.load_state_dict()` will fail loudly.
    """

    def __init__(
        self,
        hidden: int = 256,
        head_hidden: int = 64,
        input_dim: int = INPUT_DIM,
        action_dim: int = ACTION_DIM,
        aux_heads: bool = False,
        aux_lanes: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.aux_heads = aux_heads
        self.aux_lanes = aux_lanes
        self.fc1 = nn.Linear(input_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.fc3 = nn.Linear(hidden, hidden)
        self.ln3 = nn.LayerNorm(hidden)
        self.value_head = nn.Sequential(
            nn.Linear(hidden, head_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(head_hidden, 1),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(hidden, head_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(head_hidden, action_dim),
        )
        if aux_heads:
            self.aux_td5_head = nn.Sequential(
                nn.Linear(hidden, head_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(head_hidden, 1),
            )
            self.aux_td15_head = nn.Sequential(
                nn.Linear(hidden, head_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(head_hidden, 1),
            )
        if aux_lanes:
            self.aux_lanes_head = nn.Sequential(
                nn.Linear(hidden, head_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(head_hidden, 5),
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = F.relu(self.ln1(self.fc1(x)))
        h = F.relu(self.ln2(self.fc2(h)))
        h = F.relu(self.ln3(self.fc3(h)))
        value = torch.tanh(self.value_head(h))
        policy_logits = self.policy_head(h)
        out: list[torch.Tensor] = [value, policy_logits]
        if self.aux_heads:
            out.append(torch.tanh(self.aux_td5_head(h)))
            out.append(torch.tanh(self.aux_td15_head(h)))
        if self.aux_lanes:
            out.append(torch.tanh(self.aux_lanes_head(h)))
        return tuple(out)


def combined_loss(
    value_pred: torch.Tensor,
    value_target: torch.Tensor,
    policy_logits: torch.Tensor,
    policy_target: torch.Tensor,
    legal_mask: torch.Tensor,
    policy_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """AlphaZero-style joint loss: MSE on value + masked cross-entropy on policy.

    The policy cross-entropy is computed only over legal actions (we
    set logits at illegal positions to -inf before softmax). The MCTS
    visit distribution is normalized over legal actions in the
    encoder, so summing target probability over the masked positions
    gives 1.0 by construction.

    Returns (total_loss, breakdown_dict_for_logging).
    """
    # Value: simple MSE.
    value_loss = F.mse_loss(value_pred.squeeze(-1), value_target)

    # Policy: cross-entropy with a legality mask. We use -1e9 (not -inf):
    # softmax(-1e9) is effectively zero but log_softmax(-1e9) is finite, so
    # (target=0) * (log_prob=finite) = 0 at illegal positions. Using -inf
    # would give 0 * -inf = NaN under IEEE 754.
    masked_logits = policy_logits.masked_fill(~legal_mask, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    policy_loss = -(policy_target * log_probs).sum(dim=-1).mean()

    total = value_loss + policy_weight * policy_loss
    return total, {
        "loss": float(total.detach()),
        "value_loss": float(value_loss.detach()),
        "policy_loss": float(policy_loss.detach()),
    }


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
