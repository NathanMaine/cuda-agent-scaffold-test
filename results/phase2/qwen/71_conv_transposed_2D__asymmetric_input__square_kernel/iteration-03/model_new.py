import torch
import torch.nn as nn
import math
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias
        
        # Use the same parameter names as the original model's state_dict
        # Original has: conv_transpose2d.weight, conv_transpose2d.bias
        self.conv_transpose2d_weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size))
        if bias:
            self.conv_transpose2d_bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('conv_transpose2d_bias', None)
        
        nn.init.kaiming_uniform_(self.conv_transpose2d_weight, a=math.sqrt(5))
        if bias:
            fan_in = in_channels // groups * kernel_size * kernel_size
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.conv_transpose2d_bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = cuda_extension.conv_transpose_forward(
            x, self.conv_transpose2d_weight,
            self.stride, self.stride,
            self.padding, self.padding,
            self.output_padding, self.output_padding,
            self.groups,
            1
        )
        if self.bias:
            out = out + self.conv_transpose2d_bias.view(1, -1, 1, 1)
        return out