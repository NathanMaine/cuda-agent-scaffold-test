import torch
import torch.nn as nn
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
        
        # Initialize parameters
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size))
        if bias:
            self.bias_param = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias_param', None)
        
        # Initialize weight with kaiming uniform (same as PyTorch default)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            fan_in = in_channels // groups * kernel_size * kernel_size
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias_param, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use custom op
        if self.bias:
            return cuda_extension.conv_transpose_forward(
                x, self.weight, self.bias_param,
                self.stride, self.stride,
                self.padding, self.padding,
                self.output_padding, self.output_padding,
                self.groups,
                True
            )
        else:
            # Create a dummy bias tensor if not using bias
            dummy_bias = torch.empty(1, device=x.device, dtype=x.dtype)
            return cuda_extension.conv_transpose_forward(
                x, self.weight, dummy_bias,
                self.stride, self.stride,
                self.padding, self.padding,
                self.output_padding, self.output_padding,
                self.groups,
                False
            )

import math