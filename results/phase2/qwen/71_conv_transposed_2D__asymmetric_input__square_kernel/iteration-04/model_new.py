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
        
        # Create a submodule to match the state_dict structure
        # The original model has self.conv_transpose2d which is a ConvTranspose2d
        # So state_dict keys are 'conv_transpose2d.weight' and 'conv_transpose2d.bias'
        self.conv_transpose2d = nn.Module()
        self.conv_transpose2d.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size))
        if bias:
            self.conv_transpose2d.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.conv_transpose2d.register_parameter('bias', None)
        
        nn.init.kaiming_uniform_(self.conv_transpose2d.weight, a=math.sqrt(5))
        if bias:
            fan_in = in_channels // groups * kernel_size * kernel_size
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.conv_transpose2d.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = cuda_extension.conv_transpose_forward(
            x, self.conv_transpose2d.weight,
            self.stride, self.stride,
            self.padding, self.padding,
            self.output_padding, self.output_padding,
            self.groups,
            1
        )
        if self.bias:
            out = out + self.conv_transpose2d.bias.view(1, -1, 1, 1)
        return out