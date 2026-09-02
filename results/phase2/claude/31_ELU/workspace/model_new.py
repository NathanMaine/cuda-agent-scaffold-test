import torch
import torch.nn as nn
import cuda_extension

class ModelNew(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super(ModelNew, self).__init__()
        self.alpha = alpha
        self._output_buf = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._output_buf is None or self._output_buf.shape != x.shape or self._output_buf.device != x.device:
            self._output_buf = torch.empty_like(x)
        return cuda_extension.elu_forward(x, self._output_buf, self.alpha)

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]

def get_init_inputs():
    return [1.0]
