"""Small PyTorch workarounds shared by the embedding and re-ranking models."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


def realign_parameters(model: "nn.Module") -> None:
    """Copy a model's weights into normally aligned memory, leaving their values unchanged.

    Safetensors files are memory-mapped, and older files can place float32 weights at addresses
    that are not multiples of four. On Apple Silicon, matrix products on such weights return NaN.
    """
    for parameter in model.parameters():
        parameter.data = parameter.data.clone()
