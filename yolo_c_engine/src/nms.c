/*
 * nms.c — Non-Maximum Suppression (NMS) for YOLOv8 bounding box filtering
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 */
#include "nms.h"
#include <math.h>

void xywh_to_xyxy(float cx, float cy, float w, float h,
                  float *x1, float *y1, float *x2, float *y2) {
    *x1 = cx - w * 0.5f;
    *y1 = cy - h * 0.5f;
    *x2 = cx + w * 0.5f;
    *y2 = cy + h * 0.5f;
}

void xyxy_to_xywh(float x1, float y1, float x2, float y2,
                  float *cx, float *cy, float *w, float *h) {
    *cx = (x1 + x2) * 0.5f;
    *cy = (y1 + y2) * 0.5f;
    *w = x2 - x1;
    *h = y2 - y1;
}

float box_iou(const BoxScore *a, const BoxScore *b) {
    float x1 = a->x1 > b->x1 ? a->x1 : b->x1;
    float y1 = a->y1 > b->y1 ? a->y1 : b->y1;
    float x2 = a->x2 < b->x2 ? a->x2 : b->x2;
    float y2 = a->y2 < b->y2 ? a->y2 : b->y2;

    float inter_w = x2 - x1;
    float inter_h = y2 - y1;
    if (inter_w <= 0.0f || inter_h <= 0.0f) return 0.0f;

    float inter_area = inter_w * inter_h;
    float area_a = (a->x2 - a->x1) * (a->y2 - a->y1);
    float area_b = (b->x2 - b->x1) * (b->y2 - b->y1);
    float union_area = area_a + area_b - inter_area;

    return union_area > 1e-8f ? inter_area / union_area : 0.0f;
}

int nms_filter(BoxScore *boxes, int num, float iou_thresh, float conf_thresh,
                 BoxScore *out, int max_out) {
    int i, j;
    int *suppressed = (int *)calloc((size_t)num, sizeof(int));
    int count = 0;

    /* Sort boxes by score descending using simple insertion sort (efficient on small N for embedded Leon3) */
    for (i = 1; i < num; ++i) {
        BoxScore key = boxes[i];
        j = i - 1;
        while (j >= 0 && boxes[j].score < key.score) {
            boxes[j + 1] = boxes[j];
            j--;
        }
        boxes[j + 1] = key;
    }

    for (i = 0; i < num; ++i) {
        if (suppressed[i] || boxes[i].score < conf_thresh) continue;

        out[count++] = boxes[i];
        if (count >= max_out) break;

        for (j = i + 1; j < num; ++j) {
            if (suppressed[j]) continue;
            if (boxes[i].class_id == boxes[j].class_id) {
                float iou = box_iou(&boxes[i], &boxes[j]);
                if (iou > iou_thresh) {
                    suppressed[j] = 1;
                }
            }
        }
    }

    free(suppressed);
    return count;
}
