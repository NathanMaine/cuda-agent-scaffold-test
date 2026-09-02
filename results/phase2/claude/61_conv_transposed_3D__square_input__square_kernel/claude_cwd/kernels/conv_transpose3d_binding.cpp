#include <torch/extension.h>
#include <ATen/ATen.h>

torch::Tensor conv_transpose3d_forward(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
    int groups
);

void register_conv_transpose3d(pybind11::module& m) {
    m.def("conv_transpose3d_forward", &conv_transpose3d_forward, "ConvTranspose3D forward (CUDA)");
}

REGISTER_BINDING(conv_transpose3d, register_conv_transpose3d);
