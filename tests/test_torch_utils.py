import torch

from docuquery.torch_utils import realign_parameters


def test_realign_moves_weights_to_aligned_memory_and_keeps_values() -> None:
    values = torch.arange(16, dtype=torch.float32)
    raw = bytearray(2) + bytearray(values.numpy().tobytes())
    layer = torch.nn.Linear(4, 4, bias=False)
    layer.weight.data = torch.frombuffer(raw, dtype=torch.float32, offset=2).view(4, 4)
    assert layer.weight.data_ptr() % 4 != 0

    realign_parameters(layer)

    assert layer.weight.data_ptr() % 4 == 0
    assert torch.equal(layer.weight.flatten(), values)
