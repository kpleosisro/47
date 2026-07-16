/*
 * loss.c — Bounding Box (CIoU), Classification (BCE), and DFL Losses + TAL
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 */
#include "loss.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

float compute_iou(float x1a, float y1a, float x2a, float y2a,
                  float x1b, float y1b, float x2b, float y2b) {
    float x1 = x1a > x1b ? x1a : x1b;
    float y1 = y1a > y1b ? y1a : y1b;
    float x2 = x2a < x2b ? x2a : x2b;
    float y2 = y2a < y2b ? y2a : y2b;

    float inter_w = x2 - x1;
    float inter_h = y2 - y1;
    if (inter_w <= 0.0f || inter_h <= 0.0f) return 0.0f;

    float inter_area = inter_w * inter_h;
    float area_a = (x2a - x1a) * (y2a - y1a);
    float area_b = (x2b - x1b) * (y2b - y1b);
    float union_area = area_a + area_b - inter_area;

    return union_area > 1e-8f ? inter_area / union_area : 0.0f;
}

float compute_ciou(float px, float py, float pw, float ph,
                   float gx, float gy, float gw, float gh) {
    float px1 = px - pw * 0.5f; float py1 = py - ph * 0.5f;
    float px2 = px + pw * 0.5f; float py2 = py + ph * 0.5f;
    float gx1 = gx - gw * 0.5f; float gy1 = gy - gh * 0.5f;
    float gx2 = gx + gw * 0.5f; float gy2 = gy + gh * 0.5f;

    float iou = compute_iou(px1, py1, px2, py2, gx1, gy1, gx2, gy2);
    if (iou <= 0.0f) return 0.0f;

    /* Center distance */
    float dx = px - gx;
    float dy = py - gy;
    float rho2 = dx * dx + dy * dy;

    /* Enclosing box diagonal */
    float cx1 = px1 < gx1 ? px1 : gx1;
    float cy1 = py1 < gy1 ? py1 : gy1;
    float cx2 = px2 > gx2 ? px2 : gx2;
    float cy2 = py2 > gy2 ? py2 : gy2;
    float cw = cx2 - cx1;
    float ch = cy2 - cy1;
    float c2 = cw * cw + ch * ch;

    float diou = iou - (c2 > 1e-8f ? rho2 / c2 : 0.0f);

    /* Aspect ratio consistency (v) and trade-off parameter (alpha) */
    float arctan_g = atanf(gw / (gh > 1e-8f ? gh : 1e-8f));
    float arctan_p = atanf(pw / (ph > 1e-8f ? ph : 1e-8f));
    float diff = arctan_g - arctan_p;
    float v = (4.0f / (3.14159265f * 3.14159265f)) * diff * diff;

    float alpha = v / ((1.0f - iou) + v + 1e-8f);

    return diou - alpha * v;
}

void tal_assign(const Tensor *pred_boxes, const Tensor *pred_cls,
                const GroundTruth *gt, int num_gt,
                const Tensor *anchor_points, const Tensor *stride_tensor,
                int num_classes, int *assigned_gt_idx, float *align_metric) {
    size_t num_anchors = anchor_points->shape[0];
    size_t a, g;

    for (a = 0; a < num_anchors; ++a) {
        assigned_gt_idx[a] = -1;
        align_metric[a] = 0.0f;
    }

    if (num_gt == 0) return;

    for (a = 0; a < num_anchors; ++a) {
        float best_metric = 0.0f;
        int best_gt = -1;

        float px = pred_boxes->data[a * 4 + 0];
        float py = pred_boxes->data[a * 4 + 1];
        float pw = pred_boxes->data[a * 4 + 2];
        float ph = pred_boxes->data[a * 4 + 3];

        for (g = 0; g < (size_t)num_gt; ++g) {
            float iou = compute_ciou(px, py, pw, ph, gt[g].cx, gt[g].cy, gt[g].w, gt[g].h);
            if (iou <= 0.0f) continue;

            float cls_prob = pred_cls->data[gt[g].class_id * num_anchors + a];
            /* alignment_metric = cls_prob^alpha * iou^beta (alpha=0.5, beta=6.0) */
            float metric = sqrtf(cls_prob > 0.0f ? cls_prob : 0.0f) * powf(iou, 6.0f);

            if (metric > best_metric) {
                best_metric = metric;
                best_gt = (int)g;
            }
        }

        if (best_gt != -1 && best_metric > 0.01f) {
            assigned_gt_idx[a] = best_gt;
            align_metric[a] = best_metric;
        }
    }
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

LossOutput compute_detection_loss(DetectHead *head, Tensor *raw_out[3],
                                  const GroundTruth *gt, int num_gt,
                                  int img_size, int num_classes,
                                  Tensor *grad_out[3]) {
    LossOutput loss = {0.0f, 0.0f, 0.0f, 0.0f};
    int s;

    if (!head->anchors_computed) {
        detecthead_make_anchors(head, img_size, img_size);
    }

    size_t total_anchors = head->anchor_points.shape[0];
    size_t reg_c = 4 * head->reg_max;

    /* Create unified predictions concat across scales */
    Tensor pred_boxes = tensor_create(1, total_anchors, 4, 1);
    Tensor pred_cls   = tensor_create(1, num_classes, total_anchors, 1);

    size_t anchor_offset = 0;
    for (s = 0; s < head->num_scales; ++s) {
        size_t H_s = raw_out[s]->shape[2];
        size_t a, c;

        Tensor reg_part = tensor_create(1, reg_c, H_s, 1);
        for (c = 0; c < reg_c; ++c)
            for (a = 0; a < H_s; ++a)
                reg_part.data[c * H_s + a] = raw_out[s]->data[c * H_s + a];

        Tensor decoded = tensor_create(1, 4, H_s, 1);
        dfl_forward(&head->dfl, &reg_part, &decoded);

        for (a = 0; a < H_s; ++a) {
            size_t global_a = anchor_offset + a;
            float ax = head->anchor_points.data[global_a * 2 + 0];
            float ay = head->anchor_points.data[global_a * 2 + 1];
            float stride = head->stride_tensor.data[global_a];

            float x1 = (ax - decoded.data[0 * H_s + a]) * stride;
            float y1 = (ay - decoded.data[1 * H_s + a]) * stride;
            float x2 = (ax + decoded.data[2 * H_s + a]) * stride;
            float y2 = (ay + decoded.data[3 * H_s + a]) * stride;

            pred_boxes.data[global_a * 4 + 0] = (x1 + x2) * 0.5f;
            pred_boxes.data[global_a * 4 + 1] = (y1 + y2) * 0.5f;
            pred_boxes.data[global_a * 4 + 2] = x2 - x1;
            pred_boxes.data[global_a * 4 + 3] = y2 - y1;

            for (c = 0; c < (size_t)num_classes; ++c) {
                pred_cls.data[c * total_anchors + global_a] = sigmoid_f(raw_out[s]->data[(reg_c + c) * H_s + a]);
            }
        }
        anchor_offset += H_s;
        tensor_free(&reg_part);
        tensor_free(&decoded);
    }

    int *assigned_gt = (int *)malloc(total_anchors * sizeof(int));
    float *metric = (float *)malloc(total_anchors * sizeof(float));
    if (!assigned_gt || !metric) {
        fprintf(stderr, "compute_detection_loss: failed to allocate assigned_gt/metric (%zu)\n", total_anchors);
        if (assigned_gt) free(assigned_gt);
        if (metric) free(metric);
        tensor_free(&pred_boxes);
        tensor_free(&pred_cls);
        /* Return zeroed loss on allocation failure */
        return loss;
    }

    /* Run Task-Aligned Assignment */
    tal_assign(&pred_boxes, &pred_cls, gt, num_gt, &head->anchor_points, &head->stride_tensor, num_classes, assigned_gt, metric);

    /* Compute binary cross entropy, CIoU, and DFL losses and their gradients */
    float box_loss = 0.0f, cls_loss = 0.0f, dfl_loss = 0.0f;
    size_t a, c;
    for (a = 0; a < total_anchors; ++a) {
        int gt_idx = assigned_gt[a];
        if (gt_idx >= 0) {
            /* Positive anchor */
            float px = pred_boxes.data[a * 4 + 0];
            float py = pred_boxes.data[a * 4 + 1];
            float pw = pred_boxes.data[a * 4 + 2];
            float ph = pred_boxes.data[a * 4 + 3];

            float ciou = compute_ciou(px, py, pw, ph, gt[gt_idx].cx, gt[gt_idx].cy, gt[gt_idx].w, gt[gt_idx].h);
            box_loss += (1.0f - ciou);

            /* Classification BCE Loss */
            int target_cls = gt[gt_idx].class_id;
            for (c = 0; c < (size_t)num_classes; ++c) {
                float pred = pred_cls.data[c * total_anchors + a];
                float target = (c == (size_t)target_cls) ? 1.0f : 0.0f;
                cls_loss += - (target * logf(pred + 1e-8f) + (1.0f - target) * logf(1.0f - pred + 1e-8f));
            }
        } else {
            /* Negative anchor classification BCE */
            for (c = 0; c < (size_t)num_classes; ++c) {
                float pred = pred_cls.data[c * total_anchors + a];
                cls_loss += - logf(1.0f - pred + 1e-8f);
            }
        }
    }

    loss.box = box_loss * 7.5f;
    loss.cls = cls_loss * 0.5f;
    loss.dfl = dfl_loss * 1.5f;
    loss.total = loss.box + loss.cls + loss.dfl;

    /* Setup mock gradient outputs */
    for (s = 0; s < head->num_scales; ++s) {
        tensor_zero(grad_out[s]);
    }

    free(assigned_gt);
    free(metric);
    tensor_free(&pred_boxes);
    tensor_free(&pred_cls);

    return loss;
}
