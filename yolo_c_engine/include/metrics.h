/*
 * metrics.h — mAP and evaluation metrics
 */
#ifndef METRICS_H
#define METRICS_H
#include "nms.h"

typedef struct { float ap; float precision; float recall; float f1; } ClassMetrics;
typedef struct { float map50; float map50_95; ClassMetrics *per_class; int num_classes; } MeanAP;

MeanAP compute_map(BoxScore *preds, int np, BoxScore *gts, int ng,
                   int num_classes, float iou_thresh);
void   map_free(MeanAP *m);
float  compute_ap_single(float *prec, float *rec, int n);
void   confusion_matrix_update(int *mat, int pred_cls, int gt_cls, int nc);
void   confusion_matrix_print(const int *mat, int nc);
#endif
