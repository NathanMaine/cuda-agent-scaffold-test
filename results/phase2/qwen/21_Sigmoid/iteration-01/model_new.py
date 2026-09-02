import torch
import torch.nn as nn
import cuda_extension

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cuda_extension.sigmoid_forward(x)
