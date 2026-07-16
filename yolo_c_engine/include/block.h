/*
 * block.h — YOLOv8 backbone blocks in pure C.
 * Translated from ultralytics/nn/modules/block.py
 *   → Bottleneck, C2f, SPPF, DFL, Proto (segmentation), C1, C2, C3
 */
#ifndef BLOCK_H
#define BLOCK_H

#include "tensor.h"
#include "conv.h"

/* =========================================================================
 * Bottleneck — Standard residual bottleneck
 * Corresponds to: class Bottleneck(nn.Module) in block.py
 *   x → cv1(3×3) → cv2(3×3) → [+ x if shortcut and c_in==c_out]
 * ========================================================================= */
typedef struct {
    ConvBnAct cv1;       /* 3×3 conv, c_in → hidden                         */
    ConvBnAct cv2;       /* 3×3 conv, hidden → c_out                        */
    int       shortcut;  /* 1 = add residual connection                      */
    float     e;         /* expansion ratio (default 0.5)                    */
    size_t    c_in;
    size_t    c_out;
} Bottleneck;

Bottleneck bottleneck_create(size_t c_in, size_t c_out,
                             int shortcut, float e, ActivationType act);
void       bottleneck_free(Bottleneck *b);
void       bottleneck_forward(Bottleneck *b, const Tensor *x, Tensor *y,
                               int training);
void       bottleneck_backward(Bottleneck *b,
                                const Tensor *grad_y, const Tensor *x,
                                Tensor *grad_x, Tensor **grad_params,
                                size_t *num_params);

/* =========================================================================
 * C2f — Cross-Stage Partial with two conv layers and n bottlenecks
 * Corresponds to: class C2f(nn.Module) in block.py
 *
 * Architecture:
 *   x → cv1(1×1) → split into [half1, half2]
 *   half2 → through n Bottlenecks → [out0, out1, ..., outn]
 *   concat([half1, out0, ..., outn]) → cv2(1×1) → y
 * ========================================================================= */
typedef struct {
    ConvBnAct  cv1;           /* 1×1 input projection                        */
    ConvBnAct  cv2;           /* 1×1 output projection                       */
    Bottleneck *bottlenecks;  /* array of n bottlenecks                      */
    int         n;            /* number of bottlenecks                       */
    size_t      c_in;
    size_t      c_out;
    size_t      c_hidden;     /* c_out * e                                   */
} C2f;

C2f  c2f_create(size_t c_in, size_t c_out, int n, int shortcut, float e,
                ActivationType act);
void c2f_free(C2f *c);
void c2f_forward(C2f *c, const Tensor *x, Tensor *y, int training);
void c2f_backward(C2f *c, const Tensor *grad_y, const Tensor *x,
                  Tensor *grad_x, Tensor **grad_params, size_t *num_params);

/* =========================================================================
 * C1 — Single conv block (C1 in block.py)
 * x → [Conv]*n → y  (simple sequential stack)
 * ========================================================================= */
typedef struct {
    ConvBnAct *convs;
    int        n;
    size_t     c_in;
    size_t     c_out;
} C1Block;

C1Block c1block_create(size_t c_in, size_t c_out, int n, ActivationType act);
void    c1block_free(C1Block *c);
void    c1block_forward(C1Block *c, const Tensor *x, Tensor *y, int training);

/* =========================================================================
 * SPPF — Spatial Pyramid Pooling Fast
 * Corresponds to: class SPPF(nn.Module) in block.py
 *
 * Architecture:
 *   x → cv1(1×1) → maxpool → maxpool → maxpool
 *   concat(cv1_out, pool1, pool2, pool3) → cv2(1×1) → y
 * ========================================================================= */
typedef struct {
    ConvBnAct cv1;      /* 1×1 input reduction: c_in → c_hidden             */
    ConvBnAct cv2;      /* 1×1 output: 4*c_hidden → c_out                   */
    int       k;        /* maxpool kernel size (default 5)                   */
    size_t    c_in;
    size_t    c_out;
    size_t    c_hidden;
} SPPF;

SPPF sppf_create(size_t c_in, size_t c_out, int k, ActivationType act);
void sppf_free(SPPF *s);
void sppf_forward(SPPF *s, const Tensor *x, Tensor *y, int training);
void sppf_backward(SPPF *s, const Tensor *grad_y, const Tensor *x,
                   Tensor *grad_x, Tensor **grad_params, size_t *num_params);

/* =========================================================================
 * DFL — Distribution Focal Loss decode layer
 * Corresponds to: class DFL(nn.Module) in block.py
 *
 * Converts c1-channel soft distribution per coord to a single real value.
 * DFL(x) = sum_i(i * softmax(x)_i) for i in [0, c1)
 * Used in the detection head to decode bbox ltrb from distributions.
 * ========================================================================= */
typedef struct {
    int    c1;          /* number of bins (default 16 in YOLOv8)            */
    float *weights;     /* fixed weights [0, 1, 2, ..., c1-1]               */
} DFL;

DFL  dfl_create(int c1);
void dfl_free(DFL *d);
/*
 * dfl_forward:
 *   x:   [B, 4*c1, num_anchors]  — raw distribution logits
 *   out: [B, 4, num_anchors]     — decoded ltrb distances
 */
void dfl_forward(const DFL *d, const Tensor *x, Tensor *out);
void dfl_backward(const DFL *d, const Tensor *grad_out,
                  const Tensor *x, Tensor *grad_x);

/* =========================================================================
 * Proto — Prototype mask module (segmentation)
 * Corresponds to: class Proto(nn.Module) in block.py
 *
 * x [N,C,H/4,W/4] → conv3 → upsample → conv3 → conv3 → [N,32,H/2,W/2]
 * ========================================================================= */
typedef struct {
    ConvBnAct          cv1;       /* 3×3 conv: c_in → c_proto               */
    ConvTransposeLayer upsample;  /* 2× upsample                            */
    ConvBnAct          cv2;       /* 3×3 conv: c_proto → c_proto            */
    ConvBnAct          cv3;       /* 1×1 conv: c_proto → num_masks          */
    size_t             num_masks; /* default 32                              */
} Proto;

Proto proto_create(size_t c_in, size_t c_proto, size_t num_masks,
                   ActivationType act);
void  proto_free(Proto *p);
void  proto_forward(Proto *p, const Tensor *x, Tensor *y, int training);

/* =========================================================================
 * SPP — Spatial Pyramid Pooling (older, pre-SPPF)
 * Corresponds to: class SPP(nn.Module) in block.py
 * Concatenates maxpool outputs at k=5, 9, 13 then 1×1 conv.
 * ========================================================================= */
typedef struct {
    ConvBnAct cv1;
    ConvBnAct cv2;
    int       ks[3];  /* kernel sizes, default {5, 9, 13}                    */
    size_t    c_in;
    size_t    c_out;
} SPP;

SPP  spp_create(size_t c_in, size_t c_out, ActivationType act);
void spp_free(SPP *s);
void spp_forward(SPP *s, const Tensor *x, Tensor *y, int training);

/* =========================================================================
 * RepC3 — Rep-parameterized C3 (used in RT-DETR neck)
 * Corresponds to: class RepC3(nn.Module) in block.py
 * ========================================================================= */
typedef struct {
    ConvBnAct  cv1;
    ConvBnAct  cv2;
    RepConv   *rep_convs;
    int        n;
    size_t     c_in;
    size_t     c_out;
} RepC3;

RepC3 repc3_create(size_t c_in, size_t c_out, int n, float e,
                   ActivationType act);
void  repc3_free(RepC3 *r);
void  repc3_forward(RepC3 *r, const Tensor *x, Tensor *y, int training);

#endif /* BLOCK_H */
