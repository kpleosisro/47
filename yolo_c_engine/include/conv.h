/*
 * conv.h — Conv-BN-SiLU building block and variants.
 * Translated from ultralytics/nn/modules/conv.py
 *   → Conv, DWConv, ConvTranspose, RepConv, Focus
 */
#ifndef CONV_H
#define CONV_H

#include "tensor.h"

/* =========================================================================
 * ConvBnAct — Conv2d + BatchNorm + Activation (standard YOLO block)
 * Corresponds to: class Conv(nn.Module) in conv.py
 * ========================================================================= */
typedef enum {
    ACT_SILU    = 0,   /* default for YOLOv8                                */
    ACT_RELU    = 1,
    ACT_LEAKY   = 2,   /* LeakyReLU with alpha=0.1                          */
    ACT_NONE    = 3    /* linear (no activation)                            */
} ActivationType;

typedef struct {
    /* Learnable weights */
    Tensor       weight;      /* [C_out, C_in/groups, Kh, Kw]               */
    Tensor       bias;        /* [C_out] — used only if has_bias == 1        */
    BatchNorm    bn;          /* batch normalization                          */

    /* Config (fixed after creation) */
    size_t       c_in;
    size_t       c_out;
    int          kernel;
    int          stride;
    int          padding;
    int          dilation;
    int          groups;      /* 1=standard, c_in=depthwise                  */
    int          has_bias;
    ActivationType act;

    /* For backward: save input and pre-BN activations */
    Tensor       saved_input;
    Tensor       saved_prebn;
} ConvBnAct;

ConvBnAct convbnact_create(size_t c_in, size_t c_out,
                            int kernel, int stride, int padding,
                            int groups, int dilation,
                            ActivationType act);
void      convbnact_free(ConvBnAct *c);

/* Forward: x [N,C_in,H,W] → y [N,C_out,H',W'] */
void convbnact_forward(ConvBnAct *c, const Tensor *x, Tensor *y, int training);

/* Backward: returns grad w.r.t. x, updates grad_w / grad_b / grad_bn */
void convbnact_backward(ConvBnAct *c, const Tensor *grad_y,
                        Tensor *grad_x,
                        Tensor *grad_w, Tensor *grad_b,
                        Tensor *grad_gamma, Tensor *grad_beta);

/* Fuse BN into conv weights (eval / inference optimization) */
void convbnact_fuse_bn(ConvBnAct *c);

/* =========================================================================
 * DWConvBnAct — Depthwise Separable Conv
 * Corresponds to: class DWConv(Conv) in conv.py
 * ========================================================================= */
typedef struct {
    ConvBnAct dw;   /* depthwise: groups = c_in                             */
    ConvBnAct pw;   /* pointwise: 1×1, groups = 1                           */
} DWSepConv;

DWSepConv dwsepconv_create(size_t c_in, size_t c_out,
                            int kernel, int stride, ActivationType act);
void      dwsepconv_free(DWSepConv *d);
void      dwsepconv_forward(DWSepConv *d, const Tensor *x, Tensor *y, int training);
void      dwsepconv_backward(DWSepConv *d, const Tensor *grad_y,
                              Tensor *grad_x, Tensor **grad_params);

/* =========================================================================
 * Focus — slice and concatenate channels (YOLOv5 style)
 * Corresponds to: class Focus(nn.Module) in conv.py
 * focus_forward: [N,C,H,W] → [N, 4C, H/2, W/2]
 * ========================================================================= */
typedef struct {
    ConvBnAct conv;   /* applied after the slice-concat operation            */
} Focus;

Focus focus_create(size_t c_in, size_t c_out, int kernel, ActivationType act);
void  focus_free(Focus *f);
void  focus_forward(Focus *f, const Tensor *x, Tensor *y, int training);
void  focus_forward_slice(const Tensor *x, Tensor *sliced); /* pure slice op */

/* =========================================================================
 * RepConv — Re-parameterized Conv block (used in YOLOv8 pose / obb)
 * Corresponds to: class RepConv(nn.Module) in conv.py
 * In training mode: has two parallel branches (3×3 + 1×1 + identity).
 * In inference mode: fused into a single 3×3 conv.
 * ========================================================================= */
typedef struct {
    ConvBnAct conv3x3;
    ConvBnAct conv1x1;
    int       fused;       /* 1 = inference fused form                      */
    Tensor    fused_weight;
    Tensor    fused_bias;
    size_t    c_in;
    size_t    c_out;
    int       stride;
    ActivationType act;
} RepConv;

RepConv repconv_create(size_t c_in, size_t c_out, int stride, ActivationType act);
void    repconv_free(RepConv *r);
void    repconv_forward(RepConv *r, const Tensor *x, Tensor *y, int training);
void    repconv_fuse(RepConv *r);   /* fuse 3×3 + 1×1 branches into one conv */

/* =========================================================================
 * ConvTranspose — Transposed convolution (upsample in segmentation decoder)
 * Corresponds to: nn.ConvTranspose2d usage in proto module
 * ========================================================================= */
typedef struct {
    Tensor weight;   /* [C_in, C_out, Kh, Kw]                               */
    Tensor bias;     /* [C_out]                                              */
    size_t c_in;
    size_t c_out;
    int    kernel;
    int    stride;
    int    padding;
    int    out_padding;
} ConvTransposeLayer;

ConvTransposeLayer convtranspose_create(size_t c_in, size_t c_out,
                                        int kernel, int stride,
                                        int padding, int out_padding);
void   convtranspose_free(ConvTransposeLayer *ct);
void   convtranspose_forward(const ConvTransposeLayer *ct,
                             const Tensor *x, Tensor *y);
void   convtranspose_backward(const ConvTransposeLayer *ct,
                              const Tensor *grad_y, const Tensor *x,
                              Tensor *grad_x, Tensor *grad_w, Tensor *grad_b);

#endif /* CONV_H */
