import torch
import torch.nn as nn
import cuda_extension


class ModelNew(nn.Module):
    def __init__(self, alpha: float) -> None:
        super().__init__()
        self.alpha = alpha
        self._graph = None
        self._out = None
        self._last_a_ptr = None
        self._last_b_ptr = None

    def forward(self, a, b):
        a_ptr = a.data_ptr()
        b_ptr = b.data_ptr()

        if self._graph is None or a_ptr != self._last_a_ptr or b_ptr != self._last_b_ptr:
            if self._out is None:
                self._out = torch.empty_like(a)
            # Warmup outside capture
            cuda_extension.axpby_inplace(self._out, a, b, self.alpha)
            torch.cuda.synchronize()
            # Capture kernel into CUDA graph
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                cuda_extension.axpby_inplace(self._out, a, b, self.alpha)
            self._last_a_ptr = a_ptr
            self._last_b_ptr = b_ptr

        self._graph.replay()
        return self._out
