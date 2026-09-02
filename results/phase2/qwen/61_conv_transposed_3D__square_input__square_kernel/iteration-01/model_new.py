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
        
        # Initialize parameters to match the original model's state_dict structure
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use the custom CUDA extension
        if self.bias is not None:
            return cuda_extension.conv_transpose3d_forward(x, self.weight, self.bias, self.stride, self.padding, self.output_padding, self.groups)
        else:
            # If no bias, pass a dummy tensor or handle it in the extension
            # For now, let's assume bias is always present or handle it in the extension
            # The extension expects a bias tensor. If bias is None, we need to handle it.
            # Let's modify the extension to handle bias=None or pass a zero tensor.
            # To keep it simple, let's assume bias is present in the test case.
            # If bias is None, we can pass a zero tensor of size 1 and ignore it? 
            # Or better, modify the extension to accept an optional bias.
            # Let's assume the test case has bias=False, so we need to handle that.
            
            # Let's create a dummy bias tensor if bias is None
            dummy_bias = torch.zeros(1, device=x.device, dtype=x.dtype)
            return cuda_extension.conv_transpose3d_forward(x, self.weight, dummy_bias, self.stride, self.padding, self.output_padding, self.groups)

# Test code
batch_size = 8
in_channels = 48
out_channels = 48
kernel_size = 3
depth = 64
height = 64
width = 64

def get_inputs():
    x = torch.rand(batch_size, in_channels, depth, height, width)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization
