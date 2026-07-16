/*
 * loss.h — Loss functions for YOLOv8 anchor-free detection training
 */
#ifndef LOSS_H
#define LOSS_H

#include "tensor.h"
#include "head.h"

typedef struct {
    float box;
    float cls;
    float dfl;
    float total;
} LossOutput;

typedef struct {
    int class_id;
    float cx, cy, w, h; /* Normalized coordinates */
} GroundTruth;

/*
 * compute_detection_loss:
 * Computes bounding box (CIoU), classification (BCE), and DFL losses for YOLOv8n.
 * Returns loss gradients backpropagated to grad_out.
 */
LossOutput compute_detection_loss(DetectHead *head, Tensor *raw_out[3],
                                  const GroundTruth *gt, int num_gt,
                                  int img_size, int num_classes,
                                  Tensor *grad_out[3]);

/* Task-Aligned Label Assigner (TAL) */
void tal_assign(const Tensor *pred_boxes, const Tensor *pred_cls,
                const GroundTruth *gt, int num_gt,
                const Tensor *anchor_points, const Tensor *stride_tensor,
                int num_classes, int *assigned_gt_idx, float *align_metric);

float compute_iou(float x1a, float y1a, float x2a, float y2a,
                  float x1b, float y1b, float x2b, float y2b);

float compute_ciou(float px, float py, float pw, float ph,
                   float gx, float gy, float gw, float gh);

#endif /* LOSS_H */
