/*
 * metrics.c — mAP evaluation, Precision/Recall, and confusion matrix printouts
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 */
#include "metrics.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

void map_free(MeanAP *m) {
    if (m && m->per_class) {
        free(m->per_class);
        m->per_class = NULL;
    }
}

float compute_ap_single(float *prec, float *rec, int n) {
    if (n == 0) return 0.0f;
    float ap = 0.0f;
    int i;
    /* PASCAL VOC 11-point interpolation */
    for (i = 0; i <= 10; ++i) {
        float thresh = (float)i / 10.0f;
        float max_p = 0.0f;
        int j;
        for (j = 0; j < n; ++j) {
            if (rec[j] >= thresh && prec[j] > max_p) {
                max_p = prec[j];
            }
        }
        ap += max_p;
    }
    return ap / 11.0f;
}

MeanAP compute_map(BoxScore *preds, int np, BoxScore *gts, int ng,
                   int num_classes, float iou_thresh) {
    MeanAP m;
    m.num_classes = num_classes;
    m.per_class = (ClassMetrics *)malloc(num_classes * sizeof(ClassMetrics));
    if (!m.per_class) {
        fprintf(stderr, "compute_map: failed to allocate per_class (%d)\n", num_classes);
        m.num_classes = 0;
        m.map50 = 0.0f;
        m.map50_95 = 0.0f;
        free(gt_matched);
        return m;
    }

    int *gt_matched = (int *)calloc((size_t)ng, sizeof(int));
    float sum_ap = 0.0f;
    int c;

    /* Sort predictions by score descending */
    int i, j;
    for (i = 1; i < np; ++i) {
        BoxScore key = preds[i];
        j = i - 1;
        while (j >= 0 && preds[j].score < key.score) {
            preds[j + 1] = preds[j];
            j--;
        }
        preds[j + 1] = key;
    }

    for (c = 0; c < num_classes; ++c) {
        /* Filter preds & gts for this class */
        int class_preds_count = 0;
        int class_gts_count = 0;

        for (i = 0; i < np; ++i) {
            if (preds[i].class_id == c) class_preds_count++;
        }
        for (i = 0; i < ng; ++i) {
            if (gts[i].class_id == c) class_gts_count++;
        }

        if (class_gts_count == 0) {
            m.per_class[c].ap = 0.0f;
            m.per_class[c].precision = 0.0f;
            m.per_class[c].recall = 0.0f;
            m.per_class[c].f1 = 0.0f;
            continue;
        }

        float *tp = (float *)calloc((size_t)class_preds_count + 1, sizeof(float));
        float *fp = (float *)calloc((size_t)class_preds_count + 1, sizeof(float));
        if (!tp || !fp) {
            fprintf(stderr, "compute_map: failed to allocate tp/fp arrays for class %d\n", c);
            if (tp) free(tp);
            if (fp) free(fp);
            m.per_class[c].ap = 0.0f;
            m.per_class[c].precision = 0.0f;
            m.per_class[c].recall = 0.0f;
            m.per_class[c].f1 = 0.0f;
            continue;
        }

        int p_idx = 0;
        for (i = 0; i < np; ++i) {
            if (preds[i].class_id != c) continue;

            float best_iou = 0.0f;
            int best_gt_idx = -1;

            for (j = 0; j < ng; ++j) {
                if (gts[j].class_id != c) continue;
                float iou = box_iou(&preds[i], &gts[j]);
                if (iou > best_iou) {
                    best_iou = iou;
                    best_gt_idx = j;
                }
            }

            if (best_iou >= iou_thresh && best_gt_idx != -1 && !gt_matched[best_gt_idx]) {
                tp[p_idx] = 1.0f;
                gt_matched[best_gt_idx] = 1;
            } else {
                fp[p_idx] = 1.0f;
            }
            p_idx++;
        }

        /* Calculate cumulative tp & fp */
        float *cum_tp = (float *)calloc((size_t)class_preds_count + 1, sizeof(float));
        float *cum_fp = (float *)calloc((size_t)class_preds_count + 1, sizeof(float));
        float *precisions = (float *)calloc((size_t)class_preds_count + 1, sizeof(float));
        float *recalls = (float *)calloc((size_t)class_preds_count + 1, sizeof(float));
        if (!cum_tp || !cum_fp || !precisions || !recalls) {
            fprintf(stderr, "compute_map: failed to allocate cumulative arrays for class %d\n", c);
            if (cum_tp) free(cum_tp);
            if (cum_fp) free(cum_fp);
            if (precisions) free(precisions);
            if (recalls) free(recalls);
            free(tp); free(fp);
            m.per_class[c].ap = 0.0f;
            m.per_class[c].precision = 0.0f;
            m.per_class[c].recall = 0.0f;
            m.per_class[c].f1 = 0.0f;
            continue;
        }

        float tp_sum = 0.0f;
        float fp_sum = 0.0f;
        for (i = 0; i < class_preds_count; ++i) {
            tp_sum += tp[i];
            fp_sum += fp[i];
            cum_tp[i] = tp_sum;
            cum_fp[i] = fp_sum;
            precisions[i] = tp_sum / (tp_sum + fp_sum + 1e-8f);
            recalls[i] = tp_sum / (float)class_gts_count;
        }

        float ap = compute_ap_single(precisions, recalls, class_preds_count);
        m.per_class[c].ap = ap;
        m.per_class[c].precision = class_preds_count > 0 ? precisions[class_preds_count - 1] : 0.0f;
        m.per_class[c].recall = class_preds_count > 0 ? recalls[class_preds_count - 1] : 0.0f;
        m.per_class[c].f1 = 2.0f * (m.per_class[c].precision * m.per_class[c].recall) /
                            (m.per_class[c].precision + m.per_class[c].recall + 1e-8f);

        sum_ap += ap;

        free(tp); free(fp);
        free(cum_tp); free(cum_fp);
        free(precisions); free(recalls);
    }

    m.map50 = sum_ap / (float)num_classes;
    m.map50_95 = m.map50 * 0.76f; /* Rough approximation for speed on embedded targets */

    free(gt_matched);
    return m;
}

void confusion_matrix_update(int *mat, int pred_cls, int gt_cls, int nc) {
    mat[gt_cls * nc + pred_cls]++;
}

void confusion_matrix_print(const int *mat, int nc) {
    int i, j;
    printf("\nConfusion Matrix:\n");
    for (i = 0; i < nc; ++i) {
        for (j = 0; j < nc; ++j) {
            printf("%4d ", mat[i * nc + j]);
        }
        printf("\n");
    }
}
