/*
 * tensor.h — Pure C Tensor Runtime for YOLOv8 Embedded Engine
 * Target: 50 Hz CPU, 1 W power budget (ISRO Leon3/SPARC V8 mission).
 * Optimized & MISRA-C:2012 Compliant (no VLAs, no recursive functions, clean pointers).
 */
#ifndef TENSOR_H
#define TENSOR_H

#include <stddef.h>
#include <stdint.h>

/* -------------------------------------------------------------------------
 * Float32 Tensor (used during training and forward pass)
 * ------------------------------------------------------------------------- */
typedef struct {
    float   *data;        /* flat row-major data buffer                     */
    size_t   shape[4];    /* [N, C, H, W] or [C_out, C_in, K_h, K_w]       */
    size_t   size;        /* total number of elements                        */
    int32_t  dims;        /* number of valid dimensions (1–4)                */
} Tensor;

/* -------------------------------------------------------------------------
 * INT8 Quantized Tensor
 * Affine mapping: real_val = scale * (q_val - zero_point)
 * ------------------------------------------------------------------------- */
typedef struct {
    int8_t  *data;
    float    scale;
    int8_t   zero_point;
    size_t   shape[4];
    size_t   size;
    int32_t  dims;
} TensorQ8;

/* --- Creation / destruction ------------------------------------------------ */
Tensor  tensor_create(size_t d0, size_t d1, size_t d2, size_t d3);
Tensor  tensor_create_like(const Tensor *src);
Tensor  tensor_create_1d(size_t n);
void    tensor_free(Tensor *t);

TensorQ8 tensorq8_create(size_t d0, size_t d1, size_t d2, size_t d3,
                          float scale, int8_t zero_point);
void     tensorq8_free(TensorQ8 *t);

/* --- Initialization -------------------------------------------------------- */
void tensor_fill(Tensor *t, float value);
void tensor_zero(Tensor *t);
void tensor_copy(Tensor *dst, const Tensor *src);
void tensor_random_normal(Tensor *t, float mean, float std);
void tensor_random_uniform(Tensor *t, float lo, float hi);
void tensor_he_init(Tensor *t, size_t fan_in);

/* --- Element-wise math ------------------------------------------------------ */
void tensor_add_inplace(Tensor *dst, const Tensor *src);
void tensor_sub_inplace(Tensor *dst, const Tensor *src);
void tensor_mul_inplace(Tensor *dst, const Tensor *src);
void tensor_mul_scalar(Tensor *t, float s);
void tensor_axpy(Tensor *y, float a, const Tensor *x);
void tensor_clamp(Tensor *t, float lo, float hi);
float tensor_sum(const Tensor *t);
float tensor_mean(const Tensor *t);
float tensor_max(const Tensor *t);

/* --- Activations (in-place) ------------------------------------------------ */
void tensor_relu(Tensor *t);
void tensor_relu_backward(Tensor *grad, const Tensor *forward_out);
void tensor_silu(Tensor *t);
void tensor_silu_backward(Tensor *grad, const Tensor *pre_act);
void tensor_sigmoid(Tensor *t);
void tensor_sigmoid_backward(Tensor *grad, const Tensor *forward_out);
void tensor_softmax(Tensor *t, int32_t axis);

/* --- Convolution (forward) ------------------------------------------------- */
void tensor_conv2d(const Tensor *x, const Tensor *w, const Tensor *b,
                   Tensor *y, int32_t stride, int32_t padding, int32_t dilation);

void tensor_dwconv2d(const Tensor *x, const Tensor *w, const Tensor *b,
                     Tensor *y, int32_t stride, int32_t padding);

/* --- Convolution (backward) ------------------------------------------------ */
void tensor_conv2d_backward(const Tensor *x, const Tensor *w,
                             const Tensor *grad_y,
                             Tensor *grad_x, Tensor *grad_w, Tensor *grad_b,
                             int32_t stride, int32_t padding, int32_t dilation);

/* --- Batch Normalization ---------------------------------------------------- */
typedef struct {
    Tensor gamma;
    Tensor beta;
    Tensor running_mean;
    Tensor running_var;
    Tensor saved_mean;
    Tensor saved_invstd;
    float  momentum;
    float  eps;
    int32_t training;
} BatchNorm;

BatchNorm batchnorm_create(size_t num_features);
void      batchnorm_free(BatchNorm *bn);
void      batchnorm_forward(BatchNorm *bn, const Tensor *x, Tensor *y);
void      batchnorm_backward(BatchNorm *bn, const Tensor *grad_y,
                             const Tensor *x,  Tensor *grad_x,
                             Tensor *grad_gamma, Tensor *grad_beta);
void batchnorm_fuse_into_conv(const BatchNorm *bn, Tensor *w, Tensor *b);

/* --- Pooling --------------------------------------------------------------- */
void tensor_maxpool2d(const Tensor *x, Tensor *y, int32_t kernel, int32_t stride, int32_t padding);
void tensor_avgpool2d(const Tensor *x, Tensor *y, int32_t kernel, int32_t stride, int32_t padding);
void tensor_global_avgpool(const Tensor *x, Tensor *y);

/* --- Upsample / Reshape ---------------------------------------------------- */
void tensor_upsample_nearest2d(const Tensor *x, Tensor *y, int32_t scale);
void tensor_concat_channels(const Tensor *a, const Tensor *b, Tensor *out);
void tensor_reshape(Tensor *t, size_t d0, size_t d1, size_t d2, size_t d3);
void tensor_permute_3d(const Tensor *src, Tensor *dst, int32_t d0, int32_t d1, int32_t d2);

/* --- GEMM (General Matrix Multiply) --------------------------------------- */
void tensor_gemm(const float *A, const float *B, float *C,
                 size_t M, size_t K, size_t N,
                 float alpha, float beta);

/* --- Quantization helpers -------------------------------------------------- */
TensorQ8 tensor_quantize(const Tensor *t, float scale, int8_t zero_point);
Tensor   tensor_dequantize(const TensorQ8 *q);
void     tensor_calibrate_scale(const Tensor *t, float *out_scale,
                                int8_t *out_zero_point);

/* --- Utility --------------------------------------------------------------- */
void tensor_print_shape(const Tensor *t, const char *name);
size_t tensor_output_size(size_t in, int32_t kernel, int32_t stride, int32_t padding,
                          int32_t dilation);

#endif /* TENSOR_H */
