/*
 * block.c — Bottleneck, C2f, SPPF, DFL, Proto
 * Translated from ultralytics/nn/modules/block.py
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 */
#include "block.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* =========================================================================
 * Helper: round(x) as size_t, minimum 1
 * ========================================================================= */
static size_t make_divisible(float x, size_t divisor) {
    size_t v = (size_t)(x + 0.5f);
    if (v < 1) v = 1;
    /* Round up to nearest divisor */
    return ((v + divisor - 1) / divisor) * divisor;
}

/* =========================================================================
 * Bottleneck
 * ========================================================================= */
Bottleneck bottleneck_create(size_t c_in, size_t c_out,
                             int shortcut, float e, ActivationType act) {
    Bottleneck b;
    size_t hidden = make_divisible((float)c_out * e, 1);
    b.c_in = c_in; b.c_out = c_out;
    b.shortcut = shortcut && (c_in == c_out);
    b.e = e;
    b.cv1 = convbnact_create(c_in,  hidden, 3, 1, 1, 1, 1, act);
    b.cv2 = convbnact_create(hidden, c_out, 3, 1, 1, 1, 1, act);
    return b;
}

void bottleneck_free(Bottleneck *b) {
    if (!b) return;
    convbnact_free(&b->cv1);
    convbnact_free(&b->cv2);
}

void bottleneck_forward(Bottleneck *b, const Tensor *x, Tensor *y, int training) {
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];
    size_t hidden = b->cv1.c_out;
    Tensor h = tensor_create(N, hidden, H, W_s); /* same spatial (pad=1, k=3) */
    convbnact_forward(&b->cv1, x, &h, training);
    convbnact_forward(&b->cv2, &h, y, training);
    tensor_free(&h);
    if (b->shortcut) tensor_add_inplace(y, x);
}

/* =========================================================================
 * C2f — Cross-Stage Partial (from block.py)
 * ========================================================================= */
C2f c2f_create(size_t c_in, size_t c_out, int n, int shortcut, float e,
               ActivationType act) {
    C2f c;
    int i;
    c.c_in    = c_in;
    c.c_out   = c_out;
    c.n       = n;
    c.c_hidden = make_divisible((float)c_out * e, 1);

    /* cv1: 1×1 projection from c_in → 2*c_hidden (split into two halves) */
    c.cv1 = convbnact_create(c_in, 2 * c.c_hidden, 1, 1, 0, 1, 1, act);
    /* cv2: 1×1 from (2 + n)*c_hidden → c_out */
    c.cv2 = convbnact_create((2 + (size_t)n) * c.c_hidden, c_out, 1, 1, 0, 1, 1, act);

    c.bottlenecks = (Bottleneck *)malloc((size_t)n * sizeof(Bottleneck));
    if (!c.bottlenecks) {
        fprintf(stderr, "c2f_create: failed to allocate bottlenecks (%d)\n", n);
        c.n = 0;
        return c;
    }
    for (i = 0; i < n; ++i)
        c.bottlenecks[i] = bottleneck_create(c.c_hidden, c.c_hidden,
                                              shortcut, 1.0f, act);
    return c;
}

void c2f_free(C2f *c) {
    int i;
    if (!c) return;
    convbnact_free(&c->cv1);
    convbnact_free(&c->cv2);
    for (i = 0; i < c->n; ++i) bottleneck_free(&c->bottlenecks[i]);
    free(c->bottlenecks);
    c->bottlenecks = NULL;
}

void c2f_forward(C2f *c, const Tensor *x, Tensor *y, int training) {
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];
    size_t ch = c->c_hidden;
    int i;

    /* cv1 output: [N, 2*ch, H, W] */
    Tensor cv1_out = tensor_create(N, 2 * ch, H, W_s);
    convbnact_forward(&c->cv1, x, &cv1_out, training);

    /* Split into chunk_a [N,ch,H,W] and chunk_b [N,ch,H,W] */
    Tensor chunk_a = tensor_create(N, ch, H, W_s);
    Tensor chunk_b = tensor_create(N, ch, H, W_s);
    {
        size_t n, c2, h, w;
        for (n = 0; n < N; ++n)
            for (c2 = 0; c2 < ch; ++c2)
                for (h = 0; h < H; ++h)
                    for (w = 0; w < W_s; ++w) {
                        chunk_a.data[n*ch*H*W_s + c2*H*W_s + h*W_s + w]
                            = cv1_out.data[n*(2*ch)*H*W_s + c2*H*W_s + h*W_s + w];
                        chunk_b.data[n*ch*H*W_s + c2*H*W_s + h*W_s + w]
                            = cv1_out.data[n*(2*ch)*H*W_s + (ch+c2)*H*W_s + h*W_s + w];
                    }
    }
    tensor_free(&cv1_out);

    /* Run chunk_b through n bottlenecks, collecting all intermediate outputs */
    /* We need to concat [chunk_a, bn_out_0, bn_out_1, ..., bn_out_n-1] */
    size_t total_ch = (size_t)(2 + c->n) * ch;
    Tensor cat_buf = tensor_create(N, total_ch, H, W_s);
    /* Fill slot 0: chunk_a */
    {
        size_t n2, c2, h, w;
        for (n2 = 0; n2 < N; ++n2)
            for (c2 = 0; c2 < ch; ++c2)
                for (h = 0; h < H; ++h)
                    for (w = 0; w < W_s; ++w)
                        cat_buf.data[n2*total_ch*H*W_s + c2*H*W_s + h*W_s + w]
                            = chunk_a.data[n2*ch*H*W_s + c2*H*W_s + h*W_s + w];
    }
    /* Fill slot 1: chunk_b (initial) */
    Tensor bn_in  = tensor_create_like(&chunk_b);
    Tensor bn_out = tensor_create_like(&chunk_b);
    tensor_copy(&bn_in, &chunk_b);
    {
        size_t n2, c2, h, w;
        for (n2 = 0; n2 < N; ++n2)
            for (c2 = 0; c2 < ch; ++c2)
                for (h = 0; h < H; ++h)
                    for (w = 0; w < W_s; ++w)
                        cat_buf.data[n2*total_ch*H*W_s + (ch+c2)*H*W_s + h*W_s + w]
                            = chunk_b.data[n2*ch*H*W_s + c2*H*W_s + h*W_s + w];
    }
    /* Bottleneck chain — each output appended to cat_buf */
    for (i = 0; i < c->n; ++i) {
        bottleneck_forward(&c->bottlenecks[i], &bn_in, &bn_out, training);
        /* Copy to cat_buf at slot (2+i) */
        size_t slot_offset = (size_t)(2 + i) * ch;
        size_t n2, c2, h, w;
        for (n2 = 0; n2 < N; ++n2)
            for (c2 = 0; c2 < ch; ++c2)
                for (h = 0; h < H; ++h)
                    for (w = 0; w < W_s; ++w)
                        cat_buf.data[n2*total_ch*H*W_s + (slot_offset+c2)*H*W_s + h*W_s + w]
                            = bn_out.data[n2*ch*H*W_s + c2*H*W_s + h*W_s + w];
        tensor_copy(&bn_in, &bn_out);
    }
    tensor_free(&chunk_a); tensor_free(&chunk_b);
    tensor_free(&bn_in);   tensor_free(&bn_out);

    /* cv2 → output */
    convbnact_forward(&c->cv2, &cat_buf, y, training);
    tensor_free(&cat_buf);
}

/* =========================================================================
 * SPPF — Spatial Pyramid Pooling Fast (from block.py)
 * ========================================================================= */
SPPF sppf_create(size_t c_in, size_t c_out, int k, ActivationType act) {
    SPPF s;
    s.c_in    = c_in;
    s.c_out   = c_out;
    s.k       = k;
    s.c_hidden = c_in / 2;
    s.cv1 = convbnact_create(c_in,       s.c_hidden, 1, 1, 0, 1, 1, act);
    s.cv2 = convbnact_create(4*s.c_hidden, c_out,   1, 1, 0, 1, 1, act);
    return s;
}

void sppf_free(SPPF *s) {
    if (!s) return;
    convbnact_free(&s->cv1);
    convbnact_free(&s->cv2);
}

void sppf_forward(SPPF *s, const Tensor *x, Tensor *y, int training) {
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];
    int    pad = s->k / 2;

    Tensor x1 = tensor_create(N, s->c_hidden, H, W_s);
    convbnact_forward(&s->cv1, x, &x1, training);

    Tensor p1 = tensor_create(N, s->c_hidden, H, W_s);
    Tensor p2 = tensor_create(N, s->c_hidden, H, W_s);
    Tensor p3 = tensor_create(N, s->c_hidden, H, W_s);
    /* Three consecutive max-pools, same spatial size (stride=1, pad=k/2) */
    tensor_maxpool2d(&x1, &p1, s->k, 1, pad);
    tensor_maxpool2d(&p1, &p2, s->k, 1, pad);
    tensor_maxpool2d(&p2, &p3, s->k, 1, pad);

    /* Concat x1, p1, p2, p3 along channel dim */
    Tensor cat12 = tensor_create(N, 2*s->c_hidden, H, W_s);
    Tensor cat34 = tensor_create(N, 2*s->c_hidden, H, W_s);
    Tensor cat   = tensor_create(N, 4*s->c_hidden, H, W_s);
    tensor_concat_channels(&x1, &p1, &cat12);
    tensor_concat_channels(&p2, &p3, &cat34);
    tensor_concat_channels(&cat12, &cat34, &cat);

    convbnact_forward(&s->cv2, &cat, y, training);

    tensor_free(&x1); tensor_free(&p1); tensor_free(&p2); tensor_free(&p3);
    tensor_free(&cat12); tensor_free(&cat34); tensor_free(&cat);
}

/* =========================================================================
 * DFL — Distribution Focal Loss decode (from block.py)
 * ========================================================================= */
DFL dfl_create(int c1) {
    DFL d;
    int i;
    d.c1     = c1;
    d.weights = (float *)malloc((size_t)c1 * sizeof(float));
    if (!d.weights) {
        fprintf(stderr, "dfl_create: failed to allocate weights (%d)\n", c1);
        d.c1 = c1;
        d.weights = NULL;
        return d;
    }
    for (i = 0; i < c1; ++i) d.weights[i] = (float)i;
    return d;
}

void dfl_free(DFL *d) {
    if (d && d->weights) { free(d->weights); d->weights = NULL; }
}

void dfl_forward(const DFL *d, const Tensor *x, Tensor *out) {
    /* x:   [B, 4*c1, A] — raw distribution logits
       out: [B, 4,    A] — decoded ltrb distances */
    size_t B  = x->shape[0];
    size_t c1 = (size_t)d->c1;
    size_t A  = x->shape[2];  /* num anchors */
    size_t b, coord, a, k;
    float mx, sm, weighted_sum;

    /* Temp buffer for one distribution: [c1] */
    float *dist = (float *)malloc(c1 * sizeof(float));

    for (b = 0; b < B; ++b) {
        for (coord = 0; coord < 4; ++coord) {
            for (a = 0; a < A; ++a) {
                /* Extract logits for this (b, coord, a) */
                for (k = 0; k < c1; ++k)
                    dist[k] = x->data[b*(4*c1)*A + (coord*c1 + k)*A + a];
                /* Softmax */
                mx = dist[0];
                for (k = 1; k < c1; ++k) if (dist[k] > mx) mx = dist[k];
                sm = 0.0f;
                for (k = 0; k < c1; ++k) { dist[k] = expf(dist[k] - mx); sm += dist[k]; }
                /* Weighted sum (dot with [0,1,...,c1-1]) */
                weighted_sum = 0.0f;
                for (k = 0; k < c1; ++k) weighted_sum += (dist[k] / sm) * d->weights[k];
                out->data[b*4*A + coord*A + a] = weighted_sum;
            }
        }
    }
    free(dist);
}

/* =========================================================================
 * Proto — Segmentation prototype module (from block.py)
 * ========================================================================= */
Proto proto_create(size_t c_in, size_t c_proto, size_t num_masks,
                   ActivationType act) {
    Proto p;
    p.num_masks = num_masks;
    p.cv1 = convbnact_create(c_in,    c_proto,   3, 1, 1, 1, 1, act);
    p.upsample = convtranspose_create(c_proto, c_proto, 2, 2, 0, 0);
    p.cv2 = convbnact_create(c_proto,  c_proto,   3, 1, 1, 1, 1, act);
    p.cv3 = convbnact_create(c_proto,  num_masks, 1, 1, 0, 1, 1, ACT_NONE);
    return p;
}

void proto_free(Proto *p) {
    if (!p) return;
    convbnact_free(&p->cv1);
    convtranspose_free(&p->upsample);
    convbnact_free(&p->cv2);
    convbnact_free(&p->cv3);
}

void proto_forward(Proto *p, const Tensor *x, Tensor *y, int training) {
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];
    Tensor t1 = tensor_create(N, p->cv1.c_out, H,   W_s);
    Tensor t2 = tensor_create(N, p->cv1.c_out, H*2, W_s*2);
    Tensor t3 = tensor_create(N, p->cv1.c_out, H*2, W_s*2);
    convbnact_forward(&p->cv1, x, &t1, training);
    convtranspose_forward(&p->upsample, &t1, &t2);
    convbnact_forward(&p->cv2, &t2, &t3, training);
    convbnact_forward(&p->cv3, &t3, y, training);
    tensor_free(&t1); tensor_free(&t2); tensor_free(&t3);
}

/* =========================================================================
 * SPP
 * ========================================================================= */
SPP spp_create(size_t c_in, size_t c_out, ActivationType act) {
    SPP s;
    size_t hidden = c_in / 2;
    s.c_in = c_in; s.c_out = c_out;
    s.ks[0] = 5; s.ks[1] = 9; s.ks[2] = 13;
    s.cv1 = convbnact_create(c_in,        hidden, 1, 1, 0, 1, 1, act);
    s.cv2 = convbnact_create(4 * hidden, c_out,  1, 1, 0, 1, 1, act);
    return s;
}

void spp_free(SPP *s) {
    if (!s) return;
    convbnact_free(&s->cv1);
    convbnact_free(&s->cv2);
}

void spp_forward(SPP *s, const Tensor *x, Tensor *y, int training) {
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];
    size_t hidden = s->cv1.c_out;
    Tensor x1 = tensor_create(N, hidden, H, W_s);
    convbnact_forward(&s->cv1, x, &x1, training);

    Tensor pools[3];
    int i;
    for (i = 0; i < 3; ++i) {
        pools[i] = tensor_create(N, hidden, H, W_s);
        tensor_maxpool2d(&x1, &pools[i], s->ks[i], 1, s->ks[i] / 2);
    }
    Tensor cat1 = tensor_create(N, 2*hidden, H, W_s);
    Tensor cat2 = tensor_create(N, 2*hidden, H, W_s);
    Tensor cat  = tensor_create(N, 4*hidden, H, W_s);
    tensor_concat_channels(&x1, &pools[0], &cat1);
    tensor_concat_channels(&pools[1], &pools[2], &cat2);
    tensor_concat_channels(&cat1, &cat2, &cat);
    convbnact_forward(&s->cv2, &cat, y, training);

    tensor_free(&x1);
    for (i = 0; i < 3; ++i) tensor_free(&pools[i]);
    tensor_free(&cat1); tensor_free(&cat2); tensor_free(&cat);
}

/* =========================================================================
 * C1Block
 * ========================================================================= */
C1Block c1block_create(size_t c_in, size_t c_out, int n, ActivationType act) {
    C1Block c;
    int i;
    c.c_in = c_in; c.c_out = c_out; c.n = n;
    c.convs = (ConvBnAct *)malloc((size_t)n * sizeof(ConvBnAct));
    if (!c.convs) {
        fprintf(stderr, "c1block_create: failed to allocate convs (%d)\n", n);
        c.n = 0;
        c.convs = NULL;
        return c;
    }
    for (i = 0; i < n; ++i)
        c.convs[i] = convbnact_create(i == 0 ? c_in : c_out,
                                      c_out, 3, 1, 1, 1, 1, act);
    return c;
}

void c1block_free(C1Block *c) {
    int i;
    if (!c || !c->convs) return;
    for (i = 0; i < c->n; ++i) convbnact_free(&c->convs[i]);
    free(c->convs);
    c->convs = NULL;
}

void c1block_forward(C1Block *c, const Tensor *x, Tensor *y, int training) {
    int i;
    Tensor *prev = (Tensor *)x;
    Tensor tmp;
    tmp.data = NULL;
    for (i = 0; i < c->n; ++i) {
        size_t N = prev->shape[0], H = prev->shape[2], W_s = prev->shape[3];
        Tensor out = tensor_create(N, c->convs[i].c_out, H, W_s);
        convbnact_forward(&c->convs[i], prev, &out, training);
        if (tmp.data) tensor_free(&tmp);
        tmp = out;
        prev = &tmp;
    }
    tensor_copy(y, prev);
    if (tmp.data) tensor_free(&tmp);
}

/* =========================================================================
 * RepC3
 * ========================================================================= */
RepC3 repc3_create(size_t c_in, size_t c_out, int n, float e,
                   ActivationType act) {
    RepC3 r;
    size_t hidden = make_divisible((float)c_out * e, 1);
    int i;
    r.c_in = c_in; r.c_out = c_out; r.n = n;
    r.cv1 = convbnact_create(c_in, hidden, 1, 1, 0, 1, 1, act);
    r.cv2 = convbnact_create(hidden, c_out, 1, 1, 0, 1, 1, act);
    r.rep_convs = (RepConv *)malloc((size_t)n * sizeof(RepConv));
    if (!r.rep_convs) {
        fprintf(stderr, "repc3_create: failed to allocate rep_convs (%d)\n", n);
        r.n = 0;
        r.rep_convs = NULL;
        return r;
    }
    for (i = 0; i < n; ++i)
        r.rep_convs[i] = repconv_create(hidden, hidden, 1, act);
    return r;
}

void repc3_free(RepC3 *r) {
    int i;
    if (!r) return;
    convbnact_free(&r->cv1);
    convbnact_free(&r->cv2);
    for (i = 0; i < r->n; ++i) repconv_free(&r->rep_convs[i]);
    free(r->rep_convs);
    r->rep_convs = NULL;
}

void repc3_forward(RepC3 *r, const Tensor *x, Tensor *y, int training) {
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];
    Tensor h = tensor_create(N, r->cv1.c_out, H, W_s);
    convbnact_forward(&r->cv1, x, &h, training);
    int i;
    Tensor tmp_in = tensor_create_like(&h);
    Tensor tmp_out;
    tmp_out.data = NULL;
    tensor_copy(&tmp_in, &h);
    for (i = 0; i < r->n; ++i) {
        tmp_out = tensor_create_like(&tmp_in);
        repconv_forward(&r->rep_convs[i], &tmp_in, &tmp_out, training);
        tensor_copy(&tmp_in, &tmp_out);
        tensor_free(&tmp_out);
    }
    convbnact_forward(&r->cv2, &tmp_in, y, training);
    tensor_free(&h);
    tensor_free(&tmp_in);
}
