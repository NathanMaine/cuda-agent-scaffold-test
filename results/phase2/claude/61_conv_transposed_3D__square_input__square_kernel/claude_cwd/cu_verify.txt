TCO=NOT_FOUND
TCI=NOT_FOUND
const_bool_valid=True
syncthreads=True
SMEM: extern __shared__ float smem[];
SMEM: smem[i] = weight[((ci * C_out + co) * K + kd) * K * K + kh * K + kw];
SMEM: smem[i] = 0.0f;
SMEM: acc[co_l] += inp_val * smem[smem_base + co_l];
BIND_REGISTER=True
BIND_NO_PYBIND11=True
MODEL_CUDA_EXT=True
MODEL_NO_JIT=True