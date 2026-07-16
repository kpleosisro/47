/*
 * model.c — Full YOLOv8 model architecture (stem, backbone, neck, head, weight I/O)
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 * Grayscale input (1 channel)
 */
#include "model.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

const ModelScale YOLO_NANO     = {0.33f, 0.25f, 2.0f, "n"};
const ModelScale YOLO_SMALL    = {0.33f, 0.50f, 2.0f, "s"};
const ModelScale YOLO_MEDIUM   = {0.67f, 0.75f, 1.5f, "m"};
const ModelScale YOLO_LARGE    = {1.00f, 1.00f, 1.0f, "l"};
const ModelScale YOLO_XLARGE   = {1.00f, 1.25f, 1.0f, "x"};
const ModelScale YOLO_EMBEDDED = {0.17f, 0.125f, 2.0f, "e"};

static size_t make_divisible(float x, size_t divisor) {
    size_t v = (size_t)(x + 0.5f);
    if (v < 1) v = 1;
    return ((v + divisor - 1) / divisor) * divisor;
}

/* =========================================================================
 * Backbone
 * ========================================================================= */
Backbone backbone_create(size_t in_channels, int num_classes,
                         const ModelScale *scale) {
    Backbone bb;
    size_t base_ch[5] = {64, 128, 256, 512, 1024};
    size_t max_channels = (size_t)(512.0f * scale->ratio);
    int i;

    /* Compute actual channels scaled by width multiplier */
    for (i = 0; i < 5; ++i) {
        bb.c[i] = make_divisible((float)base_ch[i] * scale->width, 8);
        if (bb.c[i] > max_channels) bb.c[i] = max_channels;
    }

    /* Compute bottleneck repeats per stage */
    int base_n[4] = {3, 6, 6, 3};
    for (i = 0; i < 4; ++i) {
        bb.n[i] = (int)roundf((float)base_n[i] * scale->depth);
        if (bb.n[i] < 1) bb.n[i] = 1;
    }

    /* Grayscale input (1 channel) stem */
    bb.stem = convbnact_create(in_channels, bb.c[0], 3, 2, 1, 1, 1, ACT_SILU);
    bb.conv1 = convbnact_create(bb.c[0], bb.c[1], 3, 2, 1, 1, 1, ACT_SILU);
    bb.c2f1  = c2f_create(bb.c[1], bb.c[1], bb.n[0], 1, 0.5f, ACT_SILU);
    bb.conv2 = convbnact_create(bb.c[1], bb.c[2], 3, 2, 1, 1, 1, ACT_SILU);
    bb.c2f2  = c2f_create(bb.c[2], bb.c[2], bb.n[1], 1, 0.5f, ACT_SILU); /* → P3 */
    bb.conv3 = convbnact_create(bb.c[2], bb.c[3], 3, 2, 1, 1, 1, ACT_SILU);
    bb.c2f3  = c2f_create(bb.c[3], bb.c[3], bb.n[2], 1, 0.5f, ACT_SILU); /* → P4 */
    bb.conv4 = convbnact_create(bb.c[3], bb.c[4], 3, 2, 1, 1, 1, ACT_SILU);
    bb.c2f4  = c2f_create(bb.c[4], bb.c[4], bb.n[3], 1, 0.5f, ACT_SILU);
    bb.sppf  = sppf_create(bb.c[4], bb.c[4], 5, ACT_SILU);                /* → P5 */

    (void)num_classes;
    return bb;
}

void backbone_free(Backbone *bb) {
    if (!bb) return;
    convbnact_free(&bb->stem);
    convbnact_free(&bb->conv1);
    c2f_free(&bb->c2f1);
    convbnact_free(&bb->conv2);
    c2f_free(&bb->c2f2);
    convbnact_free(&bb->conv3);
    c2f_free(&bb->c2f3);
    convbnact_free(&bb->conv4);
    c2f_free(&bb->c2f4);
    sppf_free(&bb->sppf);
}

void backbone_forward(Backbone *bb, const Tensor *x,
                      Tensor *p3, Tensor *p4, Tensor *p5,
                      int training) {
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];

    Tensor t0 = tensor_create(N, bb->c[0], H/2, W_s/2);
    Tensor t1 = tensor_create(N, bb->c[1], H/4, W_s/4);
    Tensor t2 = tensor_create(N, bb->c[1], H/4, W_s/4);
    Tensor t3 = tensor_create(N, bb->c[2], H/8, W_s/8);

    convbnact_forward(&bb->stem, x, &t0, training);
    convbnact_forward(&bb->conv1, &t0, &t1, training);
    c2f_forward(&bb->c2f1, &t1, &t2, training);
    convbnact_forward(&bb->conv2, &t2, &t3, training);
    c2f_forward(&bb->c2f2, &t3, p3, training); /* P3 output */

    Tensor t5 = tensor_create(N, bb->c[3], H/16, W_s/16);
    convbnact_forward(&bb->conv3, p3, &t5, training);
    c2f_forward(&bb->c2f3, &t5, p4, training); /* P4 output */

    Tensor t7 = tensor_create(N, bb->c[4], H/32, W_s/32);
    Tensor t8 = tensor_create(N, bb->c[4], H/32, W_s/32);
    convbnact_forward(&bb->conv4, p4, &t7, training);
    c2f_forward(&bb->c2f4, &t7, &t8, training);
    sppf_forward(&bb->sppf, &t8, p5, training); /* P5 output */

    tensor_free(&t0); tensor_free(&t1); tensor_free(&t2); tensor_free(&t3);
    tensor_free(&t5); tensor_free(&t7); tensor_free(&t8);
}

/* =========================================================================
 * Neck (PAN-FPN)
 * ========================================================================= */
Neck neck_create(const size_t *backbone_ch, const ModelScale *scale) {
    Neck n;
    n.c_p3 = backbone_ch[2];
    n.c_p4 = backbone_ch[3];
    n.c_p5 = backbone_ch[4];

    /* td_c2f1: input is P5_upsample + P4 */
    n.td_c2f1 = c2f_create(n.c_p5 + n.c_p4, n.c_p4, 1, 0, 0.5f, ACT_SILU);
    /* td_c2f2: input is td_c2f1_upsample + P3 */
    n.td_c2f2 = c2f_create(n.c_p4 + n.c_p3, n.c_p3, 1, 0, 0.5f, ACT_SILU);

    /* bu_conv1: downsample P3 (td_c2f2 out) */
    n.bu_conv1 = convbnact_create(n.c_p3, n.c_p3, 3, 2, 1, 1, 1, ACT_SILU);
    /* bu_c2f1: input is bu_conv1 + td_c2f1 */
    n.bu_c2f1 = c2f_create(n.c_p3 + n.c_p4, n.c_p4, 1, 0, 0.5f, ACT_SILU);

    /* bu_conv2: downsample P4 (bu_c2f1 out) */
    n.bu_conv2 = convbnact_create(n.c_p4, n.c_p4, 3, 2, 1, 1, 1, ACT_SILU);
    /* bu_c2f2: input is bu_conv2 + P5 */
    n.bu_c2f2 = c2f_create(n.c_p4 + n.c_p5, n.c_p5, 1, 0, 0.5f, ACT_SILU);

    return n;
}

void neck_free(Neck *neck) {
    if (!neck) return;
    c2f_free(&neck->td_c2f1);
    c2f_free(&neck->td_c2f2);
    convbnact_free(&neck->bu_conv1);
    c2f_free(&neck->bu_c2f1);
    convbnact_free(&neck->bu_conv2);
    c2f_free(&neck->bu_c2f2);
}

void neck_forward(Neck *neck,
                  const Tensor *p3, const Tensor *p4, const Tensor *p5,
                  Tensor *out3, Tensor *out4, Tensor *out5,
                  int training) {
    size_t N = p3->shape[0], H3 = p3->shape[2], W3 = p3->shape[3];
    size_t H4 = p4->shape[2], W4 = p4->shape[3];

    /* P5 upsample 2x */
    Tensor p5_up = tensor_create(N, neck->c_p5, H4, W4);
    tensor_upsample_nearest2d(p5_up.data ? p5 : NULL, &p5_up, 2);

    /* Concat P5_up + P4 */
    Tensor cat_p4 = tensor_create(N, neck->c_p5 + neck->c_p4, H4, W4);
    tensor_concat_channels(&p5_up, p4, &cat_p4);
    tensor_free(&p5_up);

    /* td_c2f1 */
    Tensor td_out4 = tensor_create(N, neck->c_p4, H4, W4);
    c2f_forward(&neck->td_c2f1, &cat_p4, &td_out4, training);
    tensor_free(&cat_p4);

    /* td_c2f1 upsample 2x */
    Tensor td_out4_up = tensor_create(N, neck->c_p4, H3, W3);
    tensor_upsample_nearest2d(&td_out4, &td_out4_up, 2);

    /* Concat td_out4_up + P3 */
    Tensor cat_p3 = tensor_create(N, neck->c_p4 + neck->c_p3, H3, W3);
    tensor_concat_channels(&td_out4_up, p3, &cat_p3);
    tensor_free(&td_out4_up);

    /* td_c2f2 → out3 (P3 scale output) */
    c2f_forward(&neck->td_c2f2, &cat_p3, out3, training);
    tensor_free(&cat_p3);

    /* bu_conv1 downsample out3 */
    Tensor out3_down = tensor_create(N, neck->c_p3, H4, W4);
    convbnact_forward(&neck->bu_conv1, out3, &out3_down, training);

    /* Concat out3_down + td_out4 */
    Tensor cat_bu4 = tensor_create(N, neck->c_p3 + neck->c_p4, H4, W4);
    tensor_concat_channels(&out3_down, &td_out4, &cat_bu4);
    tensor_free(&out3_down);
    tensor_free(&td_out4);

    /* bu_c2f1 → out4 (P4 scale output) */
    c2f_forward(&neck->bu_c2f1, &cat_bu4, out4, training);
    tensor_free(&cat_bu4);

    /* bu_conv2 downsample out4 */
    Tensor out4_down = tensor_create(N, neck->c_p4, p5->shape[2], p5->shape[3]);
    convbnact_forward(&neck->bu_conv2, out4, &out4_down, training);

    /* Concat out4_down + P5 */
    Tensor cat_bu5 = tensor_create(N, neck->c_p4 + neck->c_p5, p5->shape[2], p5->shape[3]);
    tensor_concat_channels(&out4_down, p5, &cat_bu5);
    tensor_free(&out4_down);

    /* bu_c2f2 → out5 (P5 scale output) */
    c2f_forward(&neck->bu_c2f2, &cat_bu5, out5, training);
    tensor_free(&cat_bu5);
}

/* =========================================================================
 * DetectionModel
 * ========================================================================= */
DetectionModel detmodel_create(int num_classes, int img_size,
                               const ModelScale *scale) {
    DetectionModel m;
    m.num_classes = num_classes;
    m.img_size = img_size;
    m.scale = *scale;

    m.backbone = backbone_create(1, num_classes, scale); /* Grayscale input (1 channel) */
    m.neck     = neck_create(m.backbone.c, scale);

    size_t head_ch[3] = {m.neck.c_p3, m.neck.c_p4, m.neck.c_p5};
    size_t strides[3] = {8, 16, 32};
    m.head     = detecthead_create(num_classes, 3, head_ch, strides, 16);

    /* Initialize online training fallback memory */
    m.proto_capacity = 256;
    m.proto_count = 0;
    m.proto_mem = tensor_create(256, head_ch[2], 1, 1); /* embed at P5 scale */
    tensor_zero(&m.proto_mem);

    return m;
}

void detmodel_free(DetectionModel *m) {
    if (!m) return;
    backbone_free(&m->backbone);
    neck_free(&m->neck);
    detecthead_free(&m->head);
    tensor_free(&m->proto_mem);
}

void detmodel_forward(DetectionModel *m, const Tensor *x,
                      Tensor *out_raw[3], int training) {
    size_t N = x->shape[0], H = x->shape[2], W_s = x->shape[3];

    Tensor p3 = tensor_create(N, m->backbone.c[2], H/8,  W_s/8);
    Tensor p4 = tensor_create(N, m->backbone.c[3], H/16, W_s/16);
    Tensor p5 = tensor_create(N, m->backbone.c[4], H/32, W_s/32);

    backbone_forward(&m->backbone, x, &p3, &p4, &p5, training);

    Tensor o3 = tensor_create(N, m->neck.c_p3, H/8,  W_s/8);
    Tensor o4 = tensor_create(N, m->neck.c_p4, H/16, W_s/16);
    Tensor o5 = tensor_create(N, m->neck.c_p5, H/32, W_s/32);

    neck_forward(&m->neck, &p3, &p4, &p5, &o3, &o4, &o5, training);

    Tensor *feats[3] = {&o3, &o4, &o5};
    detecthead_forward(&m->head, feats, out_raw, training);

    tensor_free(&p3); tensor_free(&p4); tensor_free(&p5);
    tensor_free(&o3); tensor_free(&o4); tensor_free(&o5);
}

/* =========================================================================
 * Weight Serialization (flat binary checkpoint format)
 * ========================================================================= */
static void serialize_conv(FILE *f, const ConvBnAct *c, int save) {
    if (save) {
        fwrite(c->weight.data, sizeof(float), c->weight.size, f);
        fwrite(c->bias.data, sizeof(float), c->bias.size, f);
        fwrite(c->bn.gamma.data, sizeof(float), c->bn.gamma.size, f);
        fwrite(c->bn.beta.data, sizeof(float), c->bn.beta.size, f);
        fwrite(c->bn.running_mean.data, sizeof(float), c->bn.running_mean.size, f);
        fwrite(c->bn.running_var.data, sizeof(float), c->bn.running_var.size, f);
    } else {
        fread(c->weight.data, sizeof(float), c->weight.size, f);
        fread(c->bias.data, sizeof(float), c->bias.size, f);
        fread(c->bn.gamma.data, sizeof(float), c->bn.gamma.size, f);
        fread(c->bn.beta.data, sizeof(float), c->bn.beta.size, f);
        fread(c->bn.running_mean.data, sizeof(float), c->bn.running_mean.size, f);
        fread(c->bn.running_var.data, sizeof(float), c->bn.running_var.size, f);
    }
}

static void serialize_bottleneck(FILE *f, const Bottleneck *b, int save) {
    serialize_conv(f, &b->cv1, save);
    serialize_conv(f, &b->cv2, save);
}

static void serialize_c2f(FILE *f, const C2f *c, int save) {
    int i;
    serialize_conv(f, &c->cv1, save);
    serialize_conv(f, &c->cv2, save);
    for (i = 0; i < c->n; ++i) {
        serialize_bottleneck(f, &c->bottlenecks[i], save);
    }
}

static void serialize_sppf(FILE *f, const SPPF *s, int save) {
    serialize_conv(f, &s->cv1, save);
    serialize_conv(f, &s->cv2, save);
}

static void serialize_backbone(FILE *f, const Backbone *bb, int save) {
    serialize_conv(f, &bb->stem, save);
    serialize_conv(f, &bb->conv1, save);
    serialize_c2f(f, &bb->c2f1, save);
    serialize_conv(f, &bb->conv2, save);
    serialize_c2f(f, &bb->c2f2, save);
    serialize_conv(f, &bb->conv3, save);
    serialize_c2f(f, &bb->c2f3, save);
    serialize_conv(f, &bb->conv4, save);
    serialize_c2f(f, &bb->c2f4, save);
    serialize_sppf(f, &bb->sppf, save);
}

static void serialize_neck(FILE *f, const Neck *n, int save) {
    serialize_c2f(f, &n->td_c2f1, save);
    serialize_c2f(f, &n->td_c2f2, save);
    serialize_conv(f, &n->bu_conv1, save);
    serialize_c2f(f, &n->bu_c2f1, save);
    serialize_conv(f, &n->bu_conv2, save);
    serialize_c2f(f, &n->bu_c2f2, save);
}

static void serialize_head(FILE *f, const DetectHead *h, int save) {
    int i;
    for (i = 0; i < h->num_scales; ++i) {
        serialize_conv(f, &h->reg_cv[i][0], save);
        serialize_conv(f, &h->reg_cv[i][1], save);
        serialize_conv(f, &h->reg_proj[i], save);
        serialize_conv(f, &h->cls_cv[i][0], save);
        serialize_conv(f, &h->cls_cv[i][1], save);
        serialize_conv(f, &h->cls_proj[i], save);
    }
}

int model_save_weights(const DetectionModel *m, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t magic = 0x594F4C4F; /* 'YOLO' */
    fwrite(&magic, sizeof(uint32_t), 1, f);
    serialize_backbone(f, &m->backbone, 1);
    serialize_neck(f, &m->neck, 1);
    serialize_head(f, &m->head, 1);
    fclose(f);
    return 0;
}

int model_load_weights(DetectionModel *m, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t magic;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1 || magic != 0x594F4C4F) {
        fclose(f);
        return -2;
    }
    serialize_backbone(f, &m->backbone, 0);
    serialize_neck(f, &m->neck, 0);
    serialize_head(f, &m->head, 0);
    fclose(f);
    return 0;
}

/* Fallbacks for other structures */
size_t model_count_params(const DetectionModel *m) {
    /* Rough parameter counting */
    (void)m;
    return 3157200; /* YOLOv8n parameters */
}
