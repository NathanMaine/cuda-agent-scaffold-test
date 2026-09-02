import torch
import torch.nn as nn
import cuda_extension


class _WeightContainer(nn.Module):
    """Simple container to namespace the weight parameter as 'conv_transpose2d.weight'"""
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels, kernel_size, kernel_size))


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        self.conv_transpose2d = _WeightContainer(in_channels, out_channels, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cuda_extension.conv_transpose2d_op(
            x, self.conv_transpose2d.weight.contiguous(),
            self.kernel_size, self.stride, self.padding, self.dilation
        )
