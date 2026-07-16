/*
 * conv.c — Conv-BN-SiLU, DWSep, Focus, RepConv, ConvTranspose
 * Translated from ultralytics/nn/modules/conv.py
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 */
#include "conv.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* =========================================================================
 * ConvBnAct
 * ========================================================================= */
ConvBnAct convbnact_create(size_t c_in, size_t c_out,
                            int kernel, int stride, int padding,
                            int groups, int dilation,
                            ActivationType act) {
    ConvBnAct c;
    size_t cin_g = c_in / (size_t)groups;
    size_t fan_in;

    c.c_in    = c_in;   c.c_out   = c_out;
    c.kernel  = kernel; c.stride  = stride;
    c.padding = padding; c.dilation = dilation;
    c.groups  = groups; c.act     = act;
    c.has_bias = 0;  /* YOLOv8 uses BN, no conv bias */

    /* Weight: [C_out, C_in/groups, K, K] */
    c.weight = tensor_create(c_out, cin_g, (size_t)kernel, (size_t)kernel);
    c.bias   = tensor_create_1d(c_out);
    tensor_zero(&c.bias);

    /* He initialization */
    fan_in = cin_g * (size_t)(kernel * kernel);
    tensor_he_init(&c.weight, fan_in);

    c.bn = batchnorm_create(c_out);

    /* Saved tensors for backward (allocated lazily, zeroed) */
    c.saved_input.data = NULL; c.saved_input.size = 0;
    c.saved_prebn.data = NULL; c.saved_prebn.size = 0;
    return c;
}

void convbnact_free(ConvBnAct *c) {
    if (!c) return;
    tensor_free(&c->weight);
    tensor_free(&c->bias);
    batchnorm_free(&c->bn);
    if (c->saved_input.data) tensor_free(&c->saved_input);
    if (c->saved_prebn.data) tensor_free(&c->saved_prebn);
}

void convbnact_forward(ConvBnAct *c, const Tensor *x, Tensor *y, int training) {
    /* Step 1: Conv2d */
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];
    size_t out_h = tensor_output_size(H,   c->kernel, c->stride, c->padding, c->dilation);
    size_t out_w = tensor_output_size(W_s, c->kernel, c->stride, c->padding, c->dilation);
    Tensor conv_out = tensor_create(N, c->c_out, out_h, out_w);

    if (c->groups == (int)c->c_in && c->groups > 1) {
        /* depthwise */
        tensor_dwconv2d(x, &c->weight, c->has_bias ? &c->bias : NULL,
                        &conv_out, c->stride, c->padding);
    } else {
        tensor_conv2d(x, &c->weight, c->has_bias ? &c->bias : NULL,
                      &conv_out, c->stride, c->padding, c->dilation);
    }

    /* Save pre-BN output for backward */
    if (c->saved_prebn.data) tensor_free(&c->saved_prebn);
    c->saved_prebn = tensor_create_like(&conv_out);
    tensor_copy(&c->saved_prebn, &conv_out);

    /* Step 2: BatchNorm */
    c->bn.training = training;
    batchnorm_forward(&c->bn, &conv_out, y);
    tensor_free(&conv_out);

    /* Save input for backward */
    if (c->saved_input.data) tensor_free(&c->saved_input);
    c->saved_input = tensor_create_like(x);
    tensor_copy(&c->saved_input, x);

    /* Step 3: Activation in-place on y */
    switch (c->act) {
        case ACT_SILU:  tensor_silu(y);    break;
        case ACT_RELU:  tensor_relu(y);    break;
        case ACT_LEAKY: {
            size_t i;
            for (i = 0; i < y->size; ++i)
                if (y->data[i] < 0.0f) y->data[i] *= 0.1f;
            break;
        }
        case ACT_NONE: default: break;
    }
}

void convbnact_backward(ConvBnAct *c, const Tensor *grad_y,
                        Tensor *grad_x,
                        Tensor *grad_w, Tensor *grad_b,
                        Tensor *grad_gamma, Tensor *grad_beta) {
    /* grad_y is upstream gradient w.r.t. activation output */
    Tensor grad_act = tensor_create_like(grad_y);
    Tensor grad_bn  = tensor_create_like(grad_y);
    size_t i;
    tensor_copy(&grad_act, grad_y);

    /* Step 1: Activation backward (in-place on grad_act) */
    /* We need the pre-activation value; saved_prebn holds pre-BN, not pre-act.
       For SiLU/ReLU backward we need BN output (which is activation input).
       Reconstruct from saved_prebn by re-running BN in eval mode. */
    Tensor bn_out = tensor_create_like(&c->saved_prebn);
    c->bn.training = 0;
    batchnorm_forward(&c->bn, &c->saved_prebn, &bn_out);

    switch (c->act) {
        case ACT_SILU:  tensor_silu_backward(&grad_act, &bn_out); break;
        case ACT_RELU:  tensor_relu_backward(&grad_act, &bn_out); break;
        case ACT_LEAKY:
            for (i = 0; i < bn_out.size; ++i)
                if (bn_out.data[i] < 0.0f) grad_act.data[i] *= 0.1f;
            break;
        case ACT_NONE: default: break;
    }
    tensor_free(&bn_out);

    /* Step 2: BN backward */
    tensor_zero(&grad_bn);
    batchnorm_backward(&c->bn, &grad_act, &c->saved_prebn,
                       &grad_bn, grad_gamma, grad_beta);
    tensor_free(&grad_act);

    /* Step 3: Conv backward */
    tensor_conv2d_backward(&c->saved_input, &c->weight,
                           &grad_bn,
                           grad_x, grad_w, grad_b,
                           c->stride, c->padding, c->dilation);
    tensor_free(&grad_bn);
}

void convbnact_fuse_bn(ConvBnAct *c) {
    c->bn.training = 0;
    batchnorm_fuse_into_conv(&c->bn, &c->weight, &c->bias);
    c->has_bias = 1;
    /* Reset BN to identity so second call to batchnorm_forward is a no-op */
    tensor_fill(&c->bn.gamma, 1.0f);
    tensor_zero(&c->bn.beta);
    tensor_zero(&c->bn.running_mean);
    tensor_fill(&c->bn.running_var, 1.0f);
}

/* =========================================================================
 * DWSepConv
 * ========================================================================= */
DWSepConv dwsepconv_create(size_t c_in, size_t c_out,
                            int kernel, int stride, ActivationType act) {
    DWSepConv d;
    int pad = kernel / 2;
    /* Depthwise: groups = c_in, kernel×kernel, same spatial size */
    d.dw = convbnact_create(c_in, c_in, kernel, stride, pad, (int)c_in, 1, act);
    /* Pointwise: 1×1, no groups */
    d.pw = convbnact_create(c_in, c_out, 1, 1, 0, 1, 1, act);
    return d;
}

void dwsepconv_free(DWSepConv *d) {
    if (!d) return;
    convbnact_free(&d->dw);
    convbnact_free(&d->pw);
}

void dwsepconv_forward(DWSepConv *d, const Tensor *x, Tensor *y, int training) {
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];
    size_t out_h = tensor_output_size(H,   d->dw.kernel, d->dw.stride, d->dw.padding, 1);
    size_t out_w = tensor_output_size(W_s, d->dw.kernel, d->dw.stride, d->dw.padding, 1);
    Tensor dw_out = tensor_create(N, d->dw.c_out, out_h, out_w);
    convbnact_forward(&d->dw, x, &dw_out, training);
    convbnact_forward(&d->pw, &dw_out, y, training);
    tensor_free(&dw_out);
}

/* =========================================================================
 * Focus (from conv.py) — slice spatial into channels then conv
 * ========================================================================= */
Focus focus_create(size_t c_in, size_t c_out, int kernel, ActivationType act) {
    Focus f;
    int pad = kernel / 2;
    f.conv = convbnact_create(c_in * 4, c_out, kernel, 1, pad, 1, 1, act);
    return f;
}

void focus_free(Focus *f) { if (f) convbnact_free(&f->conv); }

void focus_forward_slice(const Tensor *x, Tensor *sliced) {
    /* [N, C, H, W] → [N, 4C, H/2, W/2]
       Patch: dh,dw in {0,1}, sliced[:, c*4+dh*2+dw, :, :] = x[:, c, dh::2, dw::2] */
    size_t N = x->shape[0], C = x->shape[1];
    size_t H = x->shape[2], W_s = x->shape[3];
    size_t OH = H / 2, OW = W_s / 2;
    size_t n, c, oh, ow, dh, dw;
    for (n = 0; n < N; ++n)
        for (c = 0; c < C; ++c)
            for (dh = 0; dh < 2; ++dh)
                for (dw = 0; dw < 2; ++dw) {
                    size_t oc = c * 4 + dh * 2 + dw;
                    for (oh = 0; oh < OH; ++oh)
                        for (ow = 0; ow < OW; ++ow)
                            sliced->data[n*(4*C)*OH*OW + oc*OH*OW + oh*OW + ow]
                                = x->data[n*C*H*W_s + c*H*W_s + (oh*2+dh)*W_s + (ow*2+dw)];
                }
}

void focus_forward(Focus *f, const Tensor *x, Tensor *y, int training) {
    size_t N = x->shape[0], C = x->shape[1];
    size_t OH = x->shape[2] / 2, OW = x->shape[3] / 2;
    Tensor sliced = tensor_create(N, C * 4, OH, OW);
    focus_forward_slice(x, &sliced);
    convbnact_forward(&f->conv, &sliced, y, training);
    tensor_free(&sliced);
}

/* =========================================================================
 * RepConv (from conv.py — re-parameterized conv)
 * ========================================================================= */
RepConv repconv_create(size_t c_in, size_t c_out, int stride, ActivationType act) {
    RepConv r;
    int pad = 1;
    r.c_in = c_in; r.c_out = c_out; r.stride = stride; r.act = act;
    r.conv3x3 = convbnact_create(c_in, c_out, 3, stride, pad, 1, 1, act);
    r.conv1x1 = convbnact_create(c_in, c_out, 1, stride, 0,   1, 1, act);
    r.fused = 0;
    r.fused_weight.data = NULL;
    r.fused_bias.data   = NULL;
    return r;
}

void repconv_free(RepConv *r) {
    if (!r) return;
    convbnact_free(&r->conv3x3);
    convbnact_free(&r->conv1x1);
    if (r->fused_weight.data) tensor_free(&r->fused_weight);
    if (r->fused_bias.data)   tensor_free(&r->fused_bias);
}

void repconv_forward(RepConv *r, const Tensor *x, Tensor *y, int training) {
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];
    size_t out_h = tensor_output_size(H, 3, r->stride, 1, 1);
    size_t out_w = tensor_output_size(W_s, 3, r->stride, 1, 1);
    size_t i;

    if (r->fused) {
        /* Inference mode: single 3×3 conv */
        tensor_conv2d(x, &r->fused_weight, &r->fused_bias, y, r->stride, 1, 1);
        switch (r->act) {
            case ACT_SILU:  tensor_silu(y);   break;
            case ACT_RELU:  tensor_relu(y);   break;
            case ACT_LEAKY:
                for (i = 0; i < y->size; ++i)
                    if (y->data[i] < 0.0f) y->data[i] *= 0.1f;
                break;
            default: break;
        }
        return;
    }

    Tensor out3 = tensor_create(N, r->c_out, out_h, out_w);
    Tensor out1 = tensor_create(N, r->c_out, out_h, out_w);
    convbnact_forward(&r->conv3x3, x, &out3, training);
    convbnact_forward(&r->conv1x1, x, &out1, training);
    /* Sum the two branches */
    tensor_add_inplace(&out3, &out1);
    /* Add identity branch if same spatial and channel dims */
    if (r->c_in == r->c_out && r->stride == 1) {
        tensor_add_inplace(&out3, x);
    }
    tensor_copy(y, &out3);
    tensor_free(&out3);
    tensor_free(&out1);
}

void repconv_fuse(RepConv *r) {
    /* Fuse 3×3 + 1×1 + identity into a single 3×3 conv weight+bias.
       1. Start with fused_weight = conv3x3.weight (already 3×3)
       2. Pad conv1x1 weight (1×1) to 3×3 by placing in centre [1,1]
       3. Add identity kernel (1 in centre, others 0) if c_in==c_out
       4. fused_bias = BN-fused bias from each branch summed */
    size_t C_out = r->c_out, C_in = r->c_in;
    size_t k = 3, c, ci, i;
    Tensor w3_debn, w1_debn, id_w;

    /* De-absorb BN into conv weights for each branch */
    /* Branch 3×3 */
    w3_debn = tensor_create_like(&r->conv3x3.weight);
    tensor_copy(&w3_debn, &r->conv3x3.weight);
    Tensor b3 = tensor_create_1d(C_out);
    tensor_zero(&b3);
    batchnorm_fuse_into_conv(&r->conv3x3.bn, &w3_debn, &b3);

    /* Branch 1×1 — pad to 3×3 */
    w1_debn = tensor_create(C_out, C_in, k, k);
    tensor_zero(&w1_debn);
    Tensor b1 = tensor_create_1d(C_out);
    tensor_zero(&b1);
    {
        Tensor w1_tmp = tensor_create_like(&r->conv1x1.weight);
        tensor_copy(&w1_tmp, &r->conv1x1.weight);
        batchnorm_fuse_into_conv(&r->conv1x1.bn, &w1_tmp, &b1);
        /* Place 1×1 kernel in centre [1,1] of 3×3 */
        for (c = 0; c < C_out; ++c)
            for (ci = 0; ci < C_in; ++ci)
                w1_debn.data[c*C_in*k*k + ci*k*k + 1*k + 1]
                    = w1_tmp.data[c*C_in + ci];
        tensor_free(&w1_tmp);
    }

    /* Identity kernel: only if C_in == C_out */
    id_w = tensor_create(C_out, C_in, k, k);
    tensor_zero(&id_w);
    Tensor bid = tensor_create_1d(C_out);
    tensor_zero(&bid);
    if (C_in == C_out) {
        for (c = 0; c < C_out; ++c)
            id_w.data[c*C_in*k*k + c*k*k + 1*k + 1] = 1.0f;
        /* identity has no BN — directly contributes to bias via running stats */
    }

    /* Allocate fused weight */
    if (r->fused_weight.data) tensor_free(&r->fused_weight);
    if (r->fused_bias.data)   tensor_free(&r->fused_bias);
    r->fused_weight = tensor_create(C_out, C_in, k, k);
    r->fused_bias   = tensor_create_1d(C_out);

    /* Sum all kernels */
    tensor_copy(&r->fused_weight, &w3_debn);
    tensor_add_inplace(&r->fused_weight, &w1_debn);
    tensor_add_inplace(&r->fused_weight, &id_w);

    /* Sum all biases */
    tensor_copy(&r->fused_bias, &b3);
    tensor_add_inplace(&r->fused_bias, &b1);
    tensor_add_inplace(&r->fused_bias, &bid);

    tensor_free(&w3_debn); tensor_free(&w1_debn); tensor_free(&id_w);
    tensor_free(&b3); tensor_free(&b1); tensor_free(&bid);
    (void)i;
    r->fused = 1;
}

/* =========================================================================
 * ConvTranspose
 * ========================================================================= */
ConvTransposeLayer convtranspose_create(size_t c_in, size_t c_out,
                                        int kernel, int stride,
                                        int padding, int out_padding) {
    ConvTransposeLayer ct;
    ct.c_in = c_in; ct.c_out = c_out;
    ct.kernel = kernel; ct.stride = stride;
    ct.padding = padding; ct.out_padding = out_padding;
    ct.weight = tensor_create(c_in, c_out, (size_t)kernel, (size_t)kernel);
    ct.bias   = tensor_create_1d(c_out);
    tensor_he_init(&ct.weight, c_in * (size_t)(kernel * kernel));
    tensor_zero(&ct.bias);
    return ct;
}

void convtranspose_free(ConvTransposeLayer *ct) {
    if (!ct) return;
    tensor_free(&ct->weight);
    tensor_free(&ct->bias);
}

void convtranspose_forward(const ConvTransposeLayer *ct,
                           const Tensor *x, Tensor *y) {
    /* Transposed conv: for each input position, scatter to output */
    size_t N = x->shape[0], C_in = ct->c_in, C_out = ct->c_out;
    size_t H = x->shape[2], W_s = x->shape[3];
    size_t K = (size_t)ct->kernel;
    size_t OH = (H - 1) * ct->stride - 2 * ct->padding + K + ct->out_padding;
    size_t OW = (W_s - 1) * ct->stride - 2 * ct->padding + K + ct->out_padding;
    size_t n, c_in, c_out, ih, iw, kh, kw;
    int oh, ow;

    tensor_zero(y);
    for (n = 0; n < N; ++n)
        for (c_in = 0; c_in < C_in; ++c_in)
            for (ih = 0; ih < H; ++ih)
                for (iw = 0; iw < W_s; ++iw) {
                    float xval = x->data[n*C_in*H*W_s + c_in*H*W_s + ih*W_s + iw];
                    for (c_out = 0; c_out < C_out; ++c_out)
                        for (kh = 0; kh < K; ++kh)
                            for (kw = 0; kw < K; ++kw) {
                                oh = (int)(ih * ct->stride) + (int)kh - ct->padding;
                                ow = (int)(iw * ct->stride) + (int)kw - ct->padding;
                                if (oh < 0 || oh >= (int)OH) continue;
                                if (ow < 0 || ow >= (int)OW) continue;
                                y->data[n*C_out*OH*OW + c_out*OH*OW + oh*OW + ow]
                                    += xval * ct->weight.data[c_in*C_out*K*K + c_out*K*K + kh*K + kw];
                            }
                }
    /* Add bias */
    for (n = 0; n < N; ++n)
        for (c_out = 0; c_out < C_out; ++c_out)
            for (oh = 0; oh < (int)OH; ++oh)
                for (ow = 0; ow < (int)OW; ++ow)
                    y->data[n*C_out*OH*OW + c_out*OH*OW + oh*OW + ow] += ct->bias.data[c_out];
}
