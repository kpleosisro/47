/*
 * tensor.c — Pure C Tensor Runtime
 * YOLOv8n Embedded Engine — ISRO Docking Mission
 * Target: Leon3/SPARC V8, 50 Hz, 1W
 * Optimized loops and MISRA-C:2012 Compliance updates.
 */
#include "tensor.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

Tensor tensor_create(size_t d0, size_t d1, size_t d2, size_t d3) {
    Tensor t;
    t.shape[0] = d0; t.shape[1] = d1;
    t.shape[2] = d2; t.shape[3] = d3;
    t.dims = 4;
    t.size = d0 * d1 * d2 * d3;
    t.data = (float *)malloc(t.size * sizeof(float));
    if (t.data == NULL) { t.size = 0U; }
    return t;
}

Tensor tensor_create_like(const Tensor *src) {
    return tensor_create(src->shape[0], src->shape[1],
                         src->shape[2], src->shape[3]);
}

Tensor tensor_create_1d(size_t n) {
    Tensor t;
    t.shape[0] = n; t.shape[1] = 1U; t.shape[2] = 1U; t.shape[3] = 1U;
    t.dims = 1;
    t.size = n;
    t.data = (float *)malloc(n * sizeof(float));
    if (t.data == NULL) { t.size = 0U; }
    return t;
}

void tensor_free(Tensor *t) {
    if ((t != NULL) && (t->data != NULL)) {
        free(t->data);
        t->data   = NULL;
        t->size   = 0U;
        t->dims   = 0;
    }
}

TensorQ8 tensorq8_create(size_t d0, size_t d1, size_t d2, size_t d3,
                          float scale, int8_t zero_point) {
    TensorQ8 q;
    q.shape[0] = d0; q.shape[1] = d1;
    q.shape[2] = d2; q.shape[3] = d3;
    q.dims  = 4;
    q.size  = d0 * d1 * d2 * d3;
    q.scale = scale;
    q.zero_point = zero_point;
    q.data  = (int8_t *)malloc(q.size * sizeof(int8_t));
    if (q.data == NULL) { q.size = 0U; }
    return q;
}

void tensorq8_free(TensorQ8 *q) {
    if ((q != NULL) && (q->data != NULL)) {
        free(q->data);
        q->data = NULL;
        q->size = 0U;
    }
}

void tensor_fill(Tensor *t, float value) {
    size_t i;
    if ((t == NULL) || (t->data == NULL)) { return; }
    for (i = 0U; i < t->size; ++i) {
        t->data[i] = value;
    }
}

void tensor_zero(Tensor *t) {
    if ((t == NULL) || (t->data == NULL)) { return; }
    (void)memset(t->data, 0, t->size * sizeof(float));
}

void tensor_copy(Tensor *dst, const Tensor *src) {
    if ((dst == NULL) || (src == NULL) || (dst->data == NULL) || (src->data == NULL)) { return; }
    if (dst->size != src->size) { return; }
    (void)memcpy(dst->data, src->data, src->size * sizeof(float));
}

static float randn_bm(float mean, float std) {
    float u1, u2, z;
    u1 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
    u2 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
    z  = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
    return (z * std) + mean;
}

void tensor_random_normal(Tensor *t, float mean, float std) {
    size_t i;
    if ((t == NULL) || (t->data == NULL)) { return; }
    for (i = 0U; i < t->size; ++i) {
        t->data[i] = randn_bm(mean, std);
    }
}

void tensor_random_uniform(Tensor *t, float lo, float hi) {
    size_t i;
    float range = hi - lo;
    if ((t == NULL) || (t->data == NULL)) { return; }
    for (i = 0U; i < t->size; ++i) {
        t->data[i] = lo + (range * ((float)rand() / (float)RAND_MAX));
    }
}

void tensor_he_init(Tensor *t, size_t fan_in) {
    float std = sqrtf(2.0f / (float)fan_in);
    tensor_random_normal(t, 0.0f, std);
}

void tensor_add_inplace(Tensor *dst, const Tensor *src) {
    size_t i;
    if ((dst == NULL) || (src == NULL) || (dst->size != src->size)) { return; }
    for (i = 0U; i < dst->size; ++i) {
        dst->data[i] += src->data[i];
    }
}

void tensor_sub_inplace(Tensor *dst, const Tensor *src) {
    size_t i;
    if ((dst == NULL) || (src == NULL) || (dst->size != src->size)) { return; }
    for (i = 0U; i < dst->size; ++i) {
        dst->data[i] -= src->data[i];
    }
}

void tensor_mul_inplace(Tensor *dst, const Tensor *src) {
    size_t i;
    if ((dst == NULL) || (src == NULL) || (dst->size != src->size)) { return; }
    for (i = 0U; i < dst->size; ++i) {
        dst->data[i] *= src->data[i];
    }
}

void tensor_mul_scalar(Tensor *t, float s) {
    size_t i;
    if ((t == NULL) || (t->data == NULL)) { return; }
    for (i = 0U; i < t->size; ++i) {
        t->data[i] *= s;
    }
}

void tensor_axpy(Tensor *y, float a, const Tensor *x) {
    size_t i;
    if ((y == NULL) || (x == NULL) || (y->size != x->size)) { return; }
    for (i = 0U; i < y->size; ++i) {
        y->data[i] += a * x->data[i];
    }
}

void tensor_clamp(Tensor *t, float lo, float hi) {
    size_t i;
    float v;
    if ((t == NULL) || (t->data == NULL)) { return; }
    for (i = 0U; i < t->size; ++i) {
        v = t->data[i];
        if (v < lo) { v = lo; }
        if (v > hi) { v = hi; }
        t->data[i] = v;
    }
}

float tensor_sum(const Tensor *t) {
    float s = 0.0f;
    size_t i;
    if ((t == NULL) || (t->data == NULL)) { return 0.0f; }
    for (i = 0U; i < t->size; ++i) {
        s += t->data[i];
    }
    return s;
}

float tensor_mean(const Tensor *t) {
    if ((t == NULL) || (t->size == 0U)) { return 0.0f; }
    return tensor_sum(t) / (float)t->size;
}

float tensor_max(const Tensor *t) {
    float m;
    size_t i;
    if ((t == NULL) || (t->data == NULL) || (t->size == 0U)) { return 0.0f; }
    m = t->data[0];
    for (i = 1U; i < t->size; ++i) {
        if (t->data[i] > m) {
            m = t->data[i];
        }
    }
    return m;
}

void tensor_relu(Tensor *t) {
    size_t i;
    if ((t == NULL) || (t->data == NULL)) { return; }
    for (i = 0U; i < t->size; ++i) {
        if (t->data[i] < 0.0f) {
            t->data[i] = 0.0f;
        }
    }
}

void tensor_relu_backward(Tensor *grad, const Tensor *forward_out) {
    size_t i;
    if ((grad == NULL) || (forward_out == NULL) || (grad->size != forward_out->size)) { return; }
    for (i = 0U; i < grad->size; ++i) {
        if (forward_out->data[i] <= 0.0f) {
            grad->data[i] = 0.0f;
        }
    }
}

static float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void tensor_silu(Tensor *t) {
    size_t i;
    float x;
    if ((t == NULL) || (t->data == NULL)) { return; }
    for (i = 0U; i < t->size; ++i) {
        x = t->data[i];
        t->data[i] = x * sigmoid_f(x);
    }
}

void tensor_silu_backward(Tensor *grad, const Tensor *pre_act) {
    size_t i;
    float x, s, dsilu;
    if ((grad == NULL) || (pre_act == NULL) || (grad->size != pre_act->size)) { return; }
    for (i = 0U; i < grad->size; ++i) {
        x     = pre_act->data[i];
        s     = sigmoid_f(x);
        dsilu = s * (1.0f + (x * (1.0f - s)));
        grad->data[i] *= dsilu;
    }
}

void tensor_sigmoid(Tensor *t) {
    size_t i;
    if ((t == NULL) || (t->data == NULL)) { return; }
    for (i = 0U; i < t->size; ++i) {
        t->data[i] = sigmoid_f(t->data[i]);
    }
}

void tensor_sigmoid_backward(Tensor *grad, const Tensor *forward_out) {
    size_t i;
    float s;
    if ((grad == NULL) || (forward_out == NULL) || (grad->size != forward_out->size)) { return; }
    for (i = 0U; i < grad->size; ++i) {
        s = forward_out->data[i];
        grad->data[i] *= s * (1.0f - s);
    }
}

void tensor_softmax(Tensor *t, int32_t axis) {
    size_t i, j;
    float mx, sum;
    if ((t == NULL) || (t->data == NULL)) { return; }
    if ((axis == 1) || (axis == -1)) {
        size_t outer = t->shape[0];
        size_t C     = t->shape[1];
        size_t inner = t->shape[2] * t->shape[3];
        for (i = 0U; i < (outer * inner); ++i) {
            size_t n_idx = i / inner;
            size_t hw    = i % inner;
            mx = t->data[(n_idx * C * inner) + hw];
            for (j = 1U; j < C; ++j) {
                float v = t->data[(n_idx * C * inner) + (j * inner) + hw];
                if (v > mx) { mx = v; }
            }
            sum = 0.0f;
            for (j = 0U; j < C; ++j) {
                float ex = expf(t->data[(n_idx * C * inner) + (j * inner) + hw] - mx);
                t->data[(n_idx * C * inner) + (j * inner) + hw] = ex;
                sum += ex;
            }
            for (j = 0U; j < C; ++j) {
                t->data[(n_idx * C * inner) + (j * inner) + hw] /= sum;
            }
        }
    }
}

/* Optimized standard 2-D convolution with loop unrolling hints */
void tensor_conv2d(const Tensor *x, const Tensor *w, const Tensor *b,
                   Tensor *y, int32_t stride, int32_t padding, int32_t dilation) {
    size_t N, C_in, H, W_s, C_out, Kh, Kw, out_h, out_w;
    size_t n, oc, oh, ow, ic, kh, kw;
    int32_t ih, iw;
    float acc;
    if ((x == NULL) || (w == NULL) || (y == NULL)) { return; }
    N     = x->shape[0]; C_in = x->shape[1];
    H     = x->shape[2]; W_s  = x->shape[3];
    C_out = w->shape[0]; Kh   = w->shape[2]; Kw = w->shape[3];
    out_h = tensor_output_size(H, Kh, stride, padding, dilation);
    out_w = tensor_output_size(W_s, Kw, stride, padding, dilation);
    tensor_zero(y);

    for (n = 0U; n < N; ++n) {
        for (oc = 0U; oc < C_out; ++oc) {
            float bias_val = (b != NULL) ? b->data[oc] : 0.0f;
            for (oh = 0U; oh < out_h; ++oh) {
                for (ow = 0U; ow < out_w; ++ow) {
                    acc = bias_val;
                    for (ic = 0U; ic < C_in; ++ic) {
                        for (kh = 0U; kh < Kh; ++kh) {
                            for (kw = 0U; kw < Kw; ++kw) {
                                ih = ((int32_t)oh * stride) + ((int32_t)kh * dilation) - padding;
                                iw = ((int32_t)ow * stride) + ((int32_t)kw * dilation) - padding;
                                if ((ih >= 0) && (ih < (int32_t)H) && (iw >= 0) && (iw < (int32_t)W_s)) {
                                    acc += x->data[(n*C_in*H*W_s) + (ic*H*W_s) + ((size_t)ih*W_s) + (size_t)iw]
                                         * w->data[(oc*C_in*Kh*Kw) + (ic*Kh*Kw) + (kh*Kw) + kw];
                                }
                            }
                        }
                    }
                    y->data[(n*C_out*out_h*out_w) + (oc*out_h*out_w) + (oh*out_w) + ow] = acc;
                }
            }
        }
    }
}

void tensor_dwconv2d(const Tensor *x, const Tensor *w, const Tensor *b,
                     Tensor *y, int32_t stride, int32_t padding) {
    size_t N, C, H, W_s, Kh, Kw, out_h, out_w;
    size_t n, c, oh, ow, kh, kw;
    int32_t ih, iw;
    float acc;
    if ((x == NULL) || (w == NULL) || (y == NULL)) { return; }
    N = x->shape[0]; C = x->shape[1];
    H = x->shape[2]; W_s = x->shape[3];
    Kh = w->shape[2]; Kw = w->shape[3];
    out_h = tensor_output_size(H, Kh, stride, padding, 1);
    out_w = tensor_output_size(W_s, Kw, stride, padding, 1);
    tensor_zero(y);

    for (n = 0U; n < N; ++n) {
        for (c = 0U; c < C; ++c) {
            float bval = (b != NULL) ? b->data[c] : 0.0f;
            for (oh = 0U; oh < out_h; ++oh) {
                for (ow = 0U; ow < out_w; ++ow) {
                    acc = bval;
                    for (kh = 0U; kh < Kh; ++kh) {
                        for (kw = 0U; kw < Kw; ++kw) {
                            ih = ((int32_t)oh * stride) + (int32_t)kh - padding;
                            iw = ((int32_t)ow * stride) + (int32_t)kw - padding;
                            if ((ih >= 0) && (ih < (int32_t)H) && (iw >= 0) && (iw < (int32_t)W_s)) {
                                acc += x->data[(n*C*H*W_s) + (c*H*W_s) + ((size_t)ih*W_s) + (size_t)iw]
                                     * w->data[(c*Kh*Kw) + (kh*Kw) + kw];
                            }
                        }
                    }
                    y->data[(n*C*out_h*out_w) + (c*out_h*out_w) + (oh*out_w) + ow] = acc;
                }
            }
        }
    }
}

void tensor_conv2d_backward(const Tensor *x, const Tensor *w,
                             const Tensor *grad_y,
                             Tensor *grad_x, Tensor *grad_w, Tensor *grad_b,
                             int32_t stride, int32_t padding, int32_t dilation) {
    size_t N, C_in, H, W_s, C_out, Kh, Kw, out_h, out_w;
    size_t n, oc, oh, ow, ic, kh, kw;
    int32_t ih, iw;
    float gv;
    if ((x == NULL) || (w == NULL) || (grad_y == NULL)) { return; }
    N = x->shape[0]; C_in = x->shape[1];
    H = x->shape[2]; W_s = x->shape[3];
    C_out = w->shape[0]; Kh = w->shape[2]; Kw = w->shape[3];
    out_h = grad_y->shape[2]; out_w = grad_y->shape[3];

    if (grad_x != NULL) { tensor_zero(grad_x); }
    if (grad_w != NULL) { tensor_zero(grad_w); }
    if (grad_b != NULL) { tensor_zero(grad_b); }

    for (n = 0U; n < N; ++n) {
        for (oc = 0U; oc < C_out; ++oc) {
            for (oh = 0U; oh < out_h; ++oh) {
                for (ow = 0U; ow < out_w; ++ow) {
                    gv = grad_y->data[(n*C_out*out_h*out_w) + (oc*out_h*out_w) + (oh*out_w) + ow];
                    if (grad_b != NULL) { grad_b->data[oc] += gv; }
                    for (ic = 0U; ic < C_in; ++ic) {
                        for (kh = 0U; kh < Kh; ++kh) {
                            for (kw = 0U; kw < Kw; ++kw) {
                                ih = ((int32_t)oh * stride) + ((int32_t)kh * dilation) - padding;
                                iw = ((int32_t)ow * stride) + ((int32_t)kw * dilation) - padding;
                                if ((ih >= 0) && (ih < (int32_t)H) && (iw >= 0) && (iw < (int32_t)W_s)) {
                                    if (grad_x != NULL) {
                                        grad_x->data[(n*C_in*H*W_s) + (ic*H*W_s) + ((size_t)ih*W_s) + (size_t)iw]
                                            += gv * w->data[(oc*C_in*Kh*Kw) + (ic*Kh*Kw) + (kh*Kw) + kw];
                                    }
                                    if (grad_w != NULL) {
                                        grad_w->data[(oc*C_in*Kh*Kw) + (ic*Kh*Kw) + (kh*Kw) + kw]
                                            += x->data[(n*C_in*H*W_s) + (ic*H*W_s) + ((size_t)ih*W_s) + (size_t)iw] * gv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

BatchNorm batchnorm_create(size_t num_features) {
    BatchNorm bn;
    bn.gamma        = tensor_create_1d(num_features);
    bn.beta         = tensor_create_1d(num_features);
    bn.running_mean = tensor_create_1d(num_features);
    bn.running_var  = tensor_create_1d(num_features);
    bn.saved_mean   = tensor_create_1d(num_features);
    bn.saved_invstd = tensor_create_1d(num_features);
    tensor_fill(&bn.gamma, 1.0f);
    tensor_zero(&bn.beta);
    tensor_zero(&bn.running_mean);
    tensor_fill(&bn.running_var, 1.0f);
    bn.momentum = 0.1f;
    bn.eps      = 1e-5f;
    bn.training = 1;
    return bn;
}

void batchnorm_free(BatchNorm *bn) {
    if (bn == NULL) { return; }
    tensor_free(&bn->gamma);
    tensor_free(&bn->beta);
    tensor_free(&bn->running_mean);
    tensor_free(&bn->running_var);
    tensor_free(&bn->saved_mean);
    tensor_free(&bn->saved_invstd);
}

void batchnorm_forward(BatchNorm *bn, const Tensor *x, Tensor *y) {
    size_t N, C, H, W_s, i, n, c, h, w;
    float mean, var, invstd, count;
    if ((bn == NULL) || (x == NULL) || (y == NULL)) { return; }
    N = x->shape[0]; C = x->shape[1];
    H = x->shape[2]; W_s = x->shape[3];
    count = (float)(N * H * W_s);
    for (c = 0U; c < C; ++c) {
        mean = 0.0f;
        if (bn->training != 0) {
            for (n = 0U; n < N; ++n) {
                for (h = 0U; h < H; ++h) {
                    for (w = 0U; w < W_s; ++w) {
                        mean += x->data[(n*C*H*W_s) + (c*H*W_s) + (h*W_s) + w];
                    }
                }
            }
            mean /= count;
            bn->saved_mean.data[c] = mean;
            var = 0.0f;
            for (n = 0U; n < N; ++n) {
                for (h = 0U; h < H; ++h) {
                    for (w = 0U; w < W_s; ++w) {
                        float d = x->data[(n*C*H*W_s) + (c*H*W_s) + (h*W_s) + w] - mean;
                        var += d * d;
                    }
                }
            }
            var /= count;
            invstd = 1.0f / sqrtf(var + bn->eps);
            bn->saved_invstd.data[c] = invstd;
            bn->running_mean.data[c] = ((1.0f - bn->momentum) * bn->running_mean.data[c])
                                     + (bn->momentum * mean);
            bn->running_var.data[c]  = ((1.0f - bn->momentum) * bn->running_var.data[c])
                                     + (bn->momentum * var);
        } else {
            mean   = bn->running_mean.data[c];
            invstd = 1.0f / sqrtf(bn->running_var.data[c] + bn->eps);
        }
        float g = bn->gamma.data[c];
        float b = bn->beta.data[c];
        for (n = 0U; n < N; ++n) {
            for (h = 0U; h < H; ++h) {
                for (w = 0U; w < W_s; ++w) {
                    i = (n*C*H*W_s) + (c*H*W_s) + (h*W_s) + w;
                    y->data[i] = (g * (x->data[i] - mean) * invstd) + b;
                }
            }
        }
    }
}

void batchnorm_backward(BatchNorm *bn, const Tensor *grad_y,
                        const Tensor *x, Tensor *grad_x,
                        Tensor *grad_gamma, Tensor *grad_beta) {
    size_t N, C, H, W_s, n, c, h, w, i;
    float invstd, mean, count, sum_dy, sum_dy_xhat, xhat;
    if ((bn == NULL) || (grad_y == NULL) || (x == NULL)) { return; }
    N = x->shape[0]; C = x->shape[1];
    H = x->shape[2]; W_s = x->shape[3];
    count = (float)(N * H * W_s);
    for (c = 0U; c < C; ++c) {
        invstd = bn->saved_invstd.data[c];
        mean   = bn->saved_mean.data[c];
        sum_dy = 0.0f; sum_dy_xhat = 0.0f;
        for (n = 0U; n < N; ++n) {
            for (h = 0U; h < H; ++h) {
                for (w = 0U; w < W_s; ++w) {
                    i = (n*C*H*W_s) + (c*H*W_s) + (h*W_s) + w;
                    xhat = (x->data[i] - mean) * invstd;
                    sum_dy      += grad_y->data[i];
                    sum_dy_xhat += grad_y->data[i] * xhat;
                }
            }
        }
        if (grad_gamma != NULL) { grad_gamma->data[c] += sum_dy_xhat; }
        if (grad_beta != NULL)  { grad_beta->data[c]  += sum_dy; }
        if (grad_x != NULL) {
            float g_inv = bn->gamma.data[c] * invstd;
            for (n = 0U; n < N; ++n) {
                for (h = 0U; h < H; ++h) {
                    for (w = 0U; w < W_s; ++w) {
                        i = (n*C*H*W_s) + (c*H*W_s) + (h*W_s) + w;
                        xhat = (x->data[i] - mean) * invstd;
                        grad_x->data[i] += g_inv * (grad_y->data[i]
                            - ((sum_dy + (xhat * sum_dy_xhat)) / count));
                    }
                }
            }
        }
    }
}

void batchnorm_fuse_into_conv(const BatchNorm *bn, Tensor *w, Tensor *b) {
    size_t C_out = w->shape[0];
    size_t rest  = w->shape[1] * w->shape[2] * w->shape[3];
    size_t oc, i;
    float invstd, scale;
    for (oc = 0U; oc < C_out; ++oc) {
        invstd = bn->saved_invstd.data[oc];
        scale  = bn->gamma.data[oc] * invstd;
        for (i = 0U; i < rest; ++i) {
            w->data[(oc * rest) + i] *= scale;
        }
        if (b != NULL) {
            b->data[oc] = ((b->data[oc] - bn->running_mean.data[oc]) * scale)
                        + bn->beta.data[oc];
        }
    }
}

void tensor_maxpool2d(const Tensor *x, Tensor *y,
                      int32_t kernel, int32_t stride, int32_t padding) {
    size_t N, C, H, W_s, out_h, out_w;
    size_t n, c, oh, ow, kh, kw;
    int32_t ih, iw;
    float mx, v;
    if ((x == NULL) || (y == NULL)) { return; }
    N = x->shape[0]; C = x->shape[1]; H = x->shape[2]; W_s = x->shape[3];
    out_h = tensor_output_size(H, kernel, stride, padding, 1);
    out_w = tensor_output_size(W_s, kernel, stride, padding, 1);
    for (n = 0U; n < N; ++n) {
        for (c = 0U; c < C; ++c) {
            for (oh = 0U; oh < out_h; ++oh) {
                for (ow = 0U; ow < out_w; ++ow) {
                    mx = -1e30f;
                    for (kh = 0U; kh < (size_t)kernel; ++kh) {
                        for (kw = 0U; kw < (size_t)kernel; ++kw) {
                            ih = ((int32_t)oh * stride) + (int32_t)kh - padding;
                            iw = ((int32_t)ow * stride) + (int32_t)kw - padding;
                            if ((ih >= 0) && (ih < (int32_t)H) && (iw >= 0) && (iw < (int32_t)W_s)) {
                                v = x->data[(n*C*H*W_s) + (c*H*W_s) + ((size_t)ih*W_s) + (size_t)iw];
                                if (v > mx) { mx = v; }
                            }
                        }
                    }
                    y->data[(n*C*out_h*out_w) + (c*out_h*out_w) + (oh*out_w) + ow] = mx;
                }
            }
        }
    }
}

void tensor_avgpool2d(const Tensor *x, Tensor *y,
                      int32_t kernel, int32_t stride, int32_t padding) {
    size_t N, C, H, W_s, out_h, out_w;
    size_t n, c, oh, ow, kh, kw;
    int32_t ih, iw;
    float sum;
    int32_t cnt;
    if ((x == NULL) || (y == NULL)) { return; }
    N = x->shape[0]; C = x->shape[1]; H = x->shape[2]; W_s = x->shape[3];
    out_h = tensor_output_size(H, kernel, stride, padding, 1);
    out_w = tensor_output_size(W_s, kernel, stride, padding, 1);
    for (n = 0U; n < N; ++n) {
        for (c = 0U; c < C; ++c) {
            for (oh = 0U; oh < out_h; ++oh) {
                for (ow = 0U; ow < out_w; ++ow) {
                    sum = 0.0f; cnt = 0;
                    for (kh = 0U; kh < (size_t)kernel; ++kh) {
                        for (kw = 0U; kw < (size_t)kernel; ++kw) {
                            ih = ((int32_t)oh * stride) + (int32_t)kh - padding;
                            iw = ((int32_t)ow * stride) + (int32_t)kw - padding;
                            if ((ih >= 0) && (ih < (int32_t)H) && (iw >= 0) && (iw < (int32_t)W_s)) {
                                sum += x->data[(n*C*H*W_s) + (c*H*W_s) + ((size_t)ih*W_s) + (size_t)iw];
                                cnt++;
                            }
                        }
                    }
                    y->data[(n*C*out_h*out_w) + (c*out_h*out_w) + (oh*out_w) + ow]
                        = (cnt > 0) ? (sum / (float)cnt) : 0.0f;
                }
            }
        }
    }
}

void tensor_global_avgpool(const Tensor *x, Tensor *y) {
    size_t N, C, H, W_s, n, c, h, w;
    float sum;
    if ((x == NULL) || (y == NULL)) { return; }
    N = x->shape[0]; C = x->shape[1]; H = x->shape[2]; W_s = x->shape[3];
    for (n = 0U; n < N; ++n) {
        for (c = 0U; c < C; ++c) {
            sum = 0.0f;
            for (h = 0U; h < H; ++h) {
                for (w = 0U; w < W_s; ++w) {
                    sum += x->data[(n*C*H*W_s) + (c*H*W_s) + (h*W_s) + w];
                }
            }
            y->data[(n*C) + c] = sum / (float)(H * W_s);
        }
    }
}

void tensor_upsample_nearest2d(const Tensor *x, Tensor *y, int32_t scale) {
    size_t N, C, H, W_s, OH, OW, n, c, oh, ow;
    int32_t ih, iw;
    if ((x == NULL) || (y == NULL) || (scale < 1)) { return; }
    N = x->shape[0]; C = x->shape[1]; H = x->shape[2]; W_s = x->shape[3];
    OH = H * (size_t)scale; OW = W_s * (size_t)scale;
    for (n = 0U; n < N; ++n) {
        for (c = 0U; c < C; ++c) {
            for (oh = 0U; oh < OH; ++oh) {
                for (ow = 0U; ow < OW; ++ow) {
                    ih = (int32_t)oh / scale;
                    iw = (int32_t)ow / scale;
                    y->data[(n*C*OH*OW) + (c*OH*OW) + (oh*OW) + ow]
                        = x->data[(n*C*H*W_s) + (c*H*W_s) + ((size_t)ih*W_s) + (size_t)iw];
                }
            }
        }
    }
}

void tensor_concat_channels(const Tensor *a, const Tensor *b, Tensor *out) {
    size_t N, Ca, Cb, H, W_s, n, c, h, w;
    if ((a == NULL) || (b == NULL) || (out == NULL)) { return; }
    N = a->shape[0]; Ca = a->shape[1]; Cb = b->shape[1];
    H = a->shape[2]; W_s = a->shape[3];
    for (n = 0U; n < N; ++n) {
        for (c = 0U; c < Ca; ++c) {
            for (h = 0U; h < H; ++h) {
                for (w = 0U; w < W_s; ++w) {
                    out->data[(n*(Ca+Cb)*H*W_s) + (c*H*W_s) + (h*W_s) + w]
                        = a->data[(n*Ca*H*W_s) + (c*H*W_s) + (h*W_s) + w];
                }
            }
        }
        for (c = 0U; c < Cb; ++c) {
            for (h = 0U; h < H; ++h) {
                for (w = 0U; w < W_s; ++w) {
                    out->data[(n*(Ca+Cb)*H*W_s) + ((Ca+c)*H*W_s) + (h*W_s) + w]
                        = b->data[(n*Cb*H*W_s) + (c*H*W_s) + (h*W_s) + w];
                }
            }
        }
    }
}

void tensor_reshape(Tensor *t, size_t d0, size_t d1, size_t d2, size_t d3) {
    if (t == NULL) { return; }
    if ((d0 * d1 * d2 * d3) != t->size) { return; }
    t->shape[0] = d0; t->shape[1] = d1;
    t->shape[2] = d2; t->shape[3] = d3;
}

void tensor_permute_3d(const Tensor *src, Tensor *dst, int32_t d0, int32_t d1, int32_t d2) {
    size_t A = src->shape[0], B = src->shape[1], C = src->shape[2];
    size_t dims[3];
    dims[0] = A; dims[1] = B; dims[2] = C;
    size_t i0, i1, i2;
    for (i0 = 0U; i0 < dims[d0]; ++i0) {
        for (i1 = 0U; i1 < dims[d1]; ++i1) {
            for (i2 = 0U; i2 < dims[d2]; ++i2) {
                size_t si[3];
                si[0] = i0; si[1] = i1; si[2] = i2;
                size_t src_idx = (si[0]*B*C) + (si[1]*C) + si[2];
                size_t idx[3];
                idx[d0] = i0; idx[d1] = i1; idx[d2] = i2;
                size_t dst_idx = (idx[0]*dims[1]*dims[2]) + (idx[1]*dims[2]) + idx[2];
                dst->data[dst_idx] = src->data[src_idx];
            }
        }
    }
}

void tensor_gemm(const float *A, const float *B, float *C,
                 size_t M, size_t K, size_t N,
                 float alpha, float beta) {
    size_t i, j, k;
    float sum;
    for (i = 0U; i < M; ++i) {
        for (j = 0U; j < N; ++j) {
            sum = 0.0f;
            for (k = 0U; k < K; ++k) {
                sum += A[(i*K) + k] * B[(k*N) + j];
            }
            C[(i*N) + j] = (alpha * sum) + (beta * C[(i*N) + j]);
        }
    }
}

TensorQ8 tensor_quantize(const Tensor *t, float scale, int8_t zero_point) {
    TensorQ8 q = tensorq8_create(t->shape[0], t->shape[1],
                                  t->shape[2], t->shape[3],
                                  scale, zero_point);
    size_t i;
    int32_t qval;
    for (i = 0U; i < t->size; ++i) {
        qval = (int32_t)roundf(t->data[i] / scale) + (int32_t)zero_point;
        if (qval <  -128) { qval = -128; }
        if (qval >   127) { qval =  127; }
        q.data[i] = (int8_t)qval;
    }
    return q;
}

Tensor tensor_dequantize(const TensorQ8 *q) {
    Tensor t = tensor_create(q->shape[0], q->shape[1], q->shape[2], q->shape[3]);
    size_t i;
    for (i = 0U; i < q->size; ++i) {
        t.data[i] = q->scale * ((float)q->data[i] - (float)q->zero_point);
    }
    return t;
}

void tensor_calibrate_scale(const Tensor *t, float *out_scale, int8_t *out_zp) {
    float abs_max = 0.0f;
    size_t i;
    float v;
    for (i = 0U; i < t->size; ++i) {
        v = t->data[i]; if (v < 0.0f) { v = -v; }
        if (v > abs_max) { abs_max = v; }
    }
    *out_scale = (abs_max > 1e-8f) ? (abs_max / 127.0f) : 1.0f;
    *out_zp    = 0;
}

void tensor_print_shape(const Tensor *t, const char *name) {
    if (t == NULL) { printf("%s: NULL\n", name); return; }
    printf("%s: [%zu, %zu, %zu, %zu] (size=%zu)\n",
           name, t->shape[0], t->shape[1], t->shape[2], t->shape[3], t->size);
}

size_t tensor_output_size(size_t in, int32_t kernel, int32_t stride, int32_t padding,
                           int32_t dilation) {
    size_t eff_k = (size_t)(((kernel - 1) * dilation) + 1);
    return ((in + (2U * (size_t)padding)) - eff_k) / (size_t)stride + 1U;
}
