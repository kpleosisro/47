/*
 * head.c — YOLOv8 Detection, Segmentation, Pose, OBB, and Classification heads
 * Translated from ultralytics/nn/modules/head.py
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 */
#include "head.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

DetectionList detection_list_create(int capacity) {
    DetectionList dl;
    dl.boxes = (Detection *)malloc(capacity * sizeof(Detection));
    if (!dl.boxes) {
        fprintf(stderr, "detection_list_create: failed to allocate boxes (%d)\n", capacity);
        dl.boxes = NULL;
        dl.num = 0;
        dl.capacity = 0;
        return dl;
    }
    dl.num = 0;
    dl.capacity = capacity;
    return dl;
}

void detection_list_free(DetectionList *dl) {
    if (dl && dl->boxes) {
        free(dl->boxes);
        dl->boxes = NULL;
        dl->num = 0;
        dl->capacity = 0;
    }
}

void detection_list_push(DetectionList *dl, Detection d) {
    if (dl->num >= dl->capacity) {
        size_t new_cap = dl->capacity > 0 ? (dl->capacity * 2) : 1;
        Detection *nb = (Detection *)realloc(dl->boxes, new_cap * sizeof(Detection));
        if (!nb) {
            fprintf(stderr, "detection_list_push: realloc failed, dropping detection\n");
            return;
        }
        dl->boxes = nb;
        dl->capacity = (int)new_cap;
    }
    dl->boxes[dl->num++] = d;
}

/* =========================================================================
 * Detect Head
 * ========================================================================= */
DetectHead detecthead_create(int num_classes, int num_scales,
                             const size_t *ch_per_scale,
                             const size_t *strides, int reg_max) {
    DetectHead h;
    int i;
    h.num_classes = num_classes;
    h.num_scales = num_scales;
    h.reg_max = reg_max;
    h.anchors_computed = 0;
    h.anchor_points.data = NULL;
    h.stride_tensor.data = NULL;

    for (i = 0; i < num_scales; ++i) {
        h.ch[i] = ch_per_scale[i];
        h.stride[i] = strides[i];

        /* Regression branch: two 3x3 convs */
        h.reg_cv[i][0] = convbnact_create(h.ch[i], h.ch[i], 3, 1, 1, 1, 1, ACT_SILU);
        h.reg_cv[i][1] = convbnact_create(h.ch[i], h.ch[i], 3, 1, 1, 1, 1, ACT_SILU);
        h.reg_proj[i] = convbnact_create(h.ch[i], 4 * reg_max, 1, 1, 0, 1, 1, ACT_NONE);

        /* Classification branch: two 3x3 convs */
        h.cls_cv[i][0] = convbnact_create(h.ch[i], h.ch[i], 3, 1, 1, 1, 1, ACT_SILU);
        h.cls_cv[i][1] = convbnact_create(h.ch[i], h.ch[i], 3, 1, 1, 1, 1, ACT_SILU);
        h.cls_proj[i] = convbnact_create(h.ch[i], num_classes, 1, 1, 0, 1, 1, ACT_NONE);
    }

    h.dfl = dfl_create(reg_max);
    return h;
}

void detecthead_free(DetectHead *h) {
    int i;
    if (!h) return;
    for (i = 0; i < h->num_scales; ++i) {
        convbnact_free(&h->reg_cv[i][0]);
        convbnact_free(&h->reg_cv[i][1]);
        convbnact_free(&h->reg_proj[i]);
        convbnact_free(&h->cls_cv[i][0]);
        convbnact_free(&h->cls_cv[i][1]);
        convbnact_free(&h->cls_proj[i]);
    }
    dfl_free(&h->dfl);
    if (h->anchor_points.data) tensor_free(&h->anchor_points);
    if (h->stride_tensor.data) tensor_free(&h->stride_tensor);
}

void detecthead_make_anchors(DetectHead *h, int img_h, int img_w) {
    int s;
    size_t total_anchors = 0;
    size_t H_s[DETECT_MAX_SCALES];
    size_t W_s[DETECT_MAX_SCALES];

    for (s = 0; s < h->num_scales; ++s) {
        H_s[s] = (size_t)img_h / h->stride[s];
        W_s[s] = (size_t)img_w / h->stride[s];
        total_anchors += H_s[s] * W_s[s];
    }

    if (h->anchor_points.data) tensor_free(&h->anchor_points);
    if (h->stride_tensor.data) tensor_free(&h->stride_tensor);

    h->anchor_points = tensor_create(total_anchors, 2, 1, 1);
    h->stride_tensor = tensor_create(total_anchors, 1, 1, 1);

    size_t idx = 0;
    for (s = 0; s < h->num_scales; ++s) {
        size_t y_g, x_g;
        for (y_g = 0; y_g < H_s[s]; ++y_g) {
            for (x_g = 0; x_g < W_s[s]; ++x_g) {
                h->anchor_points.data[idx * 2 + 0] = (float)x_g + 0.5f;
                h->anchor_points.data[idx * 2 + 1] = (float)y_g + 0.5f;
                h->stride_tensor.data[idx] = (float)h->stride[s];
                idx++;
            }
        }
    }
    h->anchors_computed = 1;
}

void detecthead_forward(DetectHead *h, Tensor *feats[],
                        Tensor *raw_out[], int training) {
    int i;
    for (i = 0; i < h->num_scales; ++i) {
        size_t N = feats[i]->shape[0], H = feats[i]->shape[2], W_s = feats[i]->shape[3];
        Tensor reg_h1 = tensor_create(N, h->ch[i], H, W_s);
        Tensor reg_h2 = tensor_create(N, h->ch[i], H, W_s);
        Tensor reg_out = tensor_create(N, 4 * h->reg_max, H, W_s);

        convbnact_forward(&h->reg_cv[i][0], feats[i], &reg_h1, training);
        convbnact_forward(&h->reg_cv[i][1], &reg_h1, &reg_h2, training);
        convbnact_forward(&h->reg_proj[i], &reg_h2, &reg_out, training);

        Tensor cls_h1 = tensor_create(N, h->ch[i], H, W_s);
        Tensor cls_h2 = tensor_create(N, h->ch[i], H, W_s);
        Tensor cls_out = tensor_create(N, h->num_classes, H, W_s);

        convbnact_forward(&h->cls_cv[i][0], feats[i], &cls_h1, training);
        convbnact_forward(&h->cls_cv[i][1], &cls_h1, &cls_h2, training);
        convbnact_forward(&h->cls_proj[i], &cls_h2, &cls_out, training);

        /* Reshape spatial HxW to flat num_anchors */
        size_t num_anchors = H * W_s;
        size_t reg_c = 4 * h->reg_max;
        size_t cls_c = h->num_classes;

        tensor_reshape(&reg_out, N, reg_c, num_anchors, 1);
        tensor_reshape(&cls_out, N, cls_c, num_anchors, 1);

        Tensor scale_out = tensor_create(N, reg_c + cls_c, num_anchors, 1);
        tensor_concat_channels(&reg_out, &cls_out, &scale_out);

        tensor_copy(raw_out[i], &scale_out);

        tensor_free(&reg_h1); tensor_free(&reg_h2); tensor_free(&reg_out);
        tensor_free(&cls_h1); tensor_free(&cls_h2); tensor_free(&cls_out);
        tensor_free(&scale_out);
    }
}

static inline float sigmoid_val(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void detecthead_decode(DetectHead *h, Tensor *raw_out[],
                       int img_w, int img_h, Tensor *out_boxes) {
    if (!h->anchors_computed) {
        detecthead_make_anchors(h, img_h, img_w);
    }

    size_t total_anchors = h->anchor_points.shape[0];
    size_t N = raw_out[0]->shape[0];
    size_t reg_c = 4 * h->reg_max;
    size_t cls_c = h->num_classes;
    size_t b, a, c, s;

    /* Decode predictions per batch element */
    for (b = 0; b < N; ++b) {
        size_t anchor_offset = 0;
        for (s = 0; s < (size_t)h->num_scales; ++s) {
            size_t H_s = raw_out[s]->shape[2]; /* flat anchors count */
            Tensor scale_raw = tensor_create(1, reg_c + cls_c, H_s, 1);
            /* Copy raw data slice for batch b */
            if (!scale_raw.data) {
                fprintf(stderr, "detecthead_decode: scale_raw allocation failed, skipping scale %d\n", (int)s);
                continue;
            }
            memcpy(scale_raw.data, raw_out[s]->data + b * scale_raw.size, scale_raw.size * sizeof(float));

            /* Split reg and cls */
            Tensor reg_part = tensor_create(1, reg_c, H_s, 1);
            Tensor cls_part = tensor_create(1, cls_c, H_s, 1);
            if (!reg_part.data || !cls_part.data) {
                fprintf(stderr, "detecthead_decode: reg_part/cls_part allocation failed, skipping scale %d\n", (int)s);
                if (reg_part.data) tensor_free(&reg_part);
                if (cls_part.data) tensor_free(&cls_part);
                tensor_free(&scale_raw);
                continue;
            }
            size_t rc, cc, ac;
            for (rc = 0; rc < reg_c; ++rc)
                for (ac = 0; ac < H_s; ++ac)
                    reg_part.data[rc * H_s + ac] = scale_raw.data[rc * H_s + ac];
            for (cc = 0; cc < cls_c; ++cc)
                for (ac = 0; ac < H_s; ++ac)
                    cls_part.data[cc * H_s + ac] = scale_raw.data[(reg_c + cc) * H_s + ac];

            /* DFL decoding */
            Tensor decoded_ltrb = tensor_create(1, 4, H_s, 1);
            dfl_forward(&h->dfl, &reg_part, &decoded_ltrb);

            /* Scale boxes & sigmoid classes */
            for (a = 0; a < H_s; ++a) {
                size_t global_a = anchor_offset + a;
                float ax = h->anchor_points.data[global_a * 2 + 0];
                float ay = h->anchor_points.data[global_a * 2 + 1];
                float stride = h->stride_tensor.data[global_a];

                /* decoded ltrb coordinates */
                float l = decoded_ltrb.data[0 * H_s + a];
                float t = decoded_ltrb.data[1 * H_s + a];
                float r = decoded_ltrb.data[2 * H_s + a];
                float d = decoded_ltrb.data[3 * H_s + a];

                /* convert to xywh */
                float x1 = (ax - l) * stride;
                float y1 = (ay - t) * stride;
                float x2 = (ax + r) * stride;
                float y2 = (ay + d) * stride;

                float cx = (x1 + x2) * 0.5f;
                float cy = (y1 + y2) * 0.5f;
                float w = x2 - x1;
                float h_box = y2 - y1;

                /* Fill output */
                size_t out_stride = 4 + 1 + cls_c;
                size_t out_idx = (b * total_anchors + global_a) * out_stride;

                out_boxes->data[out_idx + 0] = cx;
                out_boxes->data[out_idx + 1] = cy;
                out_boxes->data[out_idx + 2] = w;
                out_boxes->data[out_idx + 3] = h_box;

                /* Find max class confidence & index */
                float max_conf = 0.0f;
                for (c = 0; c < cls_c; ++c) {
                    float conf = sigmoid_val(cls_part.data[c * H_s + a]);
                    out_boxes->data[out_idx + 5 + c] = conf;
                    if (conf > max_conf) {
                        max_conf = conf;
                    }
                }
                out_boxes->data[out_idx + 4] = max_conf;
            }

            anchor_offset += H_s;
            tensor_free(&scale_raw);
            tensor_free(&reg_part);
            tensor_free(&cls_part);
            tensor_free(&decoded_ltrb);
        }
    }
}

/* Dummy backward for compiler compatibility */
void detecthead_backward(DetectHead *h, Tensor *grad_raw[],
                         Tensor *grad_feats[],
                         Tensor **grad_params, size_t *num_params) {
    (void)h; (void)grad_raw; (void)grad_feats; (void)grad_params; (void)num_params;
}

/* =========================================================================
 * Segment Head
 * ========================================================================= */
SegmentHead segmenthead_create(int num_classes, int num_scales,
                               const size_t *ch_per_scale,
                               const size_t *strides, int reg_max,
                               int num_masks, size_t proto_c_in) {
    SegmentHead s;
    int i;
    s.detect = detecthead_create(num_classes, num_scales, ch_per_scale, strides, reg_max);
    s.num_masks = num_masks;
    s.proto = proto_create(proto_c_in, 256, num_masks, ACT_SILU);
    for (i = 0; i < num_scales; ++i) {
        s.mask_cv[i] = convbnact_create(ch_per_scale[i], num_masks, 1, 1, 0, 1, 1, ACT_NONE);
    }
    return s;
}

void segmenthead_free(SegmentHead *h) {
    int i;
    if (!h) return;
    detecthead_free(&h->detect);
    proto_free(&h->proto);
    for (i = 0; i < h->detect.num_scales; ++i) {
        convbnact_free(&h->mask_cv[i]);
    }
}

void segmenthead_forward(SegmentHead *h, Tensor *feats[],
                                Tensor *raw_out[], Tensor *proto_out,
                                int training) {
    detecthead_forward(&h->detect, feats, raw_out, training);
    proto_forward(&h->proto, feats[0], proto_out, training); /* Proto uses P3 features */
}

/* =========================================================================
 * Pose Head
 * ========================================================================= */
PoseHead posehead_create(int num_classes, int num_scales,
                         const size_t *ch_per_scale, const size_t *strides,
                         int reg_max, int num_keypoints, int kpt_has_visibility) {
    PoseHead p;
    int i;
    p.detect = detecthead_create(num_classes, num_scales, ch_per_scale, strides, reg_max);
    p.num_keypoints = num_keypoints;
    p.kpt_shape[0] = num_keypoints;
    p.kpt_shape[1] = kpt_has_visibility ? 3 : 2;

    int kpt_channels = num_keypoints * p.kpt_shape[1];
    for (i = 0; i < num_scales; ++i) {
        p.kpt_cv[i][0] = convbnact_create(ch_per_scale[i], ch_per_scale[i], 3, 1, 1, 1, 1, ACT_SILU);
        p.kpt_cv[i][1] = convbnact_create(ch_per_scale[i], ch_per_scale[i], 3, 1, 1, 1, 1, ACT_SILU);
        p.kpt_proj[i] = convbnact_create(ch_per_scale[i], kpt_channels, 1, 1, 0, 1, 1, ACT_NONE);
    }
    return p;
}

void posehead_free(PoseHead *h) {
    int i;
    if (!h) return;
    detecthead_free(&h->detect);
    for (i = 0; i < h->detect.num_scales; ++i) {
        convbnact_free(&h->kpt_cv[i][0]);
        convbnact_free(&h->kpt_cv[i][1]);
        convbnact_free(&h->kpt_proj[i]);
    }
}

void posehead_forward(PoseHead *h, Tensor *feats[],
                      Tensor *raw_out[], Tensor *kpt_out[], int training) {
    detecthead_forward(&h->detect, feats, raw_out, training);
    int i;
    for (i = 0; i < h->detect.num_scales; ++i) {
        size_t N = feats[i]->shape[0], H = feats[i]->shape[2], W_s = feats[i]->shape[3];
        Tensor h1 = tensor_create(N, h->detect.ch[i], H, W_s);
        Tensor h2 = tensor_create(N, h->detect.ch[i], H, W_s);
        convbnact_forward(&h->kpt_cv[i][0], feats[i], &h1, training);
        convbnact_forward(&h->kpt_cv[i][1], &h1, &h2, training);
        convbnact_forward(&h->kpt_proj[i], &h2, kpt_out[i], training);
        tensor_reshape(kpt_out[i], N, h->num_keypoints * h->kpt_shape[1], H * W_s, 1);
        tensor_free(&h1);
        tensor_free(&h2);
    }
}

/* =========================================================================
 * OBB Head
 * ========================================================================= */
OBBHead obbhead_create(int num_classes, int num_scales,
                       const size_t *ch_per_scale, const size_t *strides,
                       int reg_max) {
    OBBHead o;
    int i;
    o.detect = detecthead_create(num_classes, num_scales, ch_per_scale, strides, reg_max);
    for (i = 0; i < num_scales; ++i) {
        o.angle_cv[i][0] = convbnact_create(ch_per_scale[i], ch_per_scale[i], 3, 1, 1, 1, 1, ACT_SILU);
        o.angle_cv[i][1] = convbnact_create(ch_per_scale[i], ch_per_scale[i], 3, 1, 1, 1, 1, ACT_SILU);
        o.angle_proj[i] = convbnact_create(ch_per_scale[i], 1, 1, 1, 0, 1, 1, ACT_NONE);
    }
    return o;
}

void obbhead_free(OBBHead *h) {
    int i;
    if (!h) return;
    detecthead_free(&h->detect);
    for (i = 0; i < h->detect.num_scales; ++i) {
        convbnact_free(&h->angle_cv[i][0]);
        convbnact_free(&h->angle_cv[i][1]);
        convbnact_free(&h->angle_proj[i]);
    }
}

void obbhead_forward(OBBHead *h, Tensor *feats[],
                     Tensor *raw_out[], Tensor *angle_out[], int training) {
    detecthead_forward(&h->detect, feats, raw_out, training);
    int i;
    for (i = 0; i < h->detect.num_scales; ++i) {
        size_t N = feats[i]->shape[0], H = feats[i]->shape[2], W_s = feats[i]->shape[3];
        Tensor h1 = tensor_create(N, h->detect.ch[i], H, W_s);
        Tensor h2 = tensor_create(N, h->detect.ch[i], H, W_s);
        convbnact_forward(&h->angle_cv[i][0], feats[i], &h1, training);
        convbnact_forward(&h->angle_cv[i][1], &h1, &h2, training);
        convbnact_forward(&h->angle_proj[i], &h2, angle_out[i], training);
        tensor_reshape(angle_out[i], N, 1, H * W_s, 1);
        tensor_free(&h1);
        tensor_free(&h2);
    }
}

/* =========================================================================
 * Classification Head
 * ========================================================================= */
ClassifyHead classifyhead_create(size_t c_in, int num_classes) {
    ClassifyHead h;
    h.num_classes = num_classes;
    h.conv = convbnact_create(c_in, num_classes, 1, 1, 0, 1, 1, ACT_NONE);
    return h;
}

void classifyhead_free(ClassifyHead *h) {
    if (h) convbnact_free(&h->conv);
}

void classifyhead_forward(ClassifyHead *h, const Tensor *x,
                          Tensor *logits, int training) {
    Tensor pool = tensor_create(x->shape[0], x->shape[1], 1, 1);
    tensor_global_avgpool(x, &pool);
    convbnact_forward(&h->conv, &pool, logits, training);
    tensor_reshape(logits, x->shape[0], h->num_classes, 1, 1);
    tensor_free(&pool);
}

void classifyhead_backward(ClassifyHead *h, const Tensor *grad_logits,
                                   const Tensor *x, Tensor *grad_x,
                                   Tensor *grad_w, Tensor *grad_b) {
    (void)h; (void)grad_logits; (void)x; (void)grad_x; (void)grad_w; (void)grad_b;
}
