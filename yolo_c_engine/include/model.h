/*
 * model.h — Full YOLOv8 model definitions in pure C.
 * Translated from ultralytics/nn/tasks.py and ultralytics/models/yolo/
 *   → DetectionModel, SegmentationModel, PoseModel, OBBModel, ClassificationModel
 *
 * Each model contains:
 *   Backbone (stem + C2f stages)
 *   Neck     (PAN-FPN: SPPF + upsample + C2f fusion)
 *   Head     (Detect / Segment / Pose / OBB / Classify)
 */
#ifndef MODEL_H
#define MODEL_H

#include "tensor.h"
#include "conv.h"
#include "block.h"
#include "head.h"
#include <stddef.h>

/* =========================================================================
 * Model scale configs (mirroring YOLOv8 n/s/m/l/x depth/width multipliers)
 * ========================================================================= */
typedef struct {
    float depth;    /* depth multiplier  (n=0.33, s=0.33, m=0.67, l=1.0, x=1.0) */
    float width;    /* channel multiplier(n=0.25, s=0.50, m=0.75, l=1.0, x=1.25) */
    float ratio;    /* max channel ratio (n=2.0,  s=2.0,  m=1.5,  l=1.0, x=1.0)  */
    char  name[4];  /* "n", "s", "m", "l", "x"                                    */
} ModelScale;

/* Pre-defined scales matching YOLOv8 */
extern const ModelScale YOLO_NANO;    /* YOLOv8n — embedded target           */
extern const ModelScale YOLO_SMALL;   /* YOLOv8s                             */
extern const ModelScale YOLO_MEDIUM;  /* YOLOv8m                             */
extern const ModelScale YOLO_LARGE;   /* YOLOv8l                             */
extern const ModelScale YOLO_XLARGE;  /* YOLOv8x                             */

/* Extra-nano scale for 50 Hz / 1 W embedded targets (custom ISRO scale) */
extern const ModelScale YOLO_EMBEDDED;  /* depth=0.17, width=0.125           */

/* =========================================================================
 * Backbone — Shared across all model types
 * YOLOv8 backbone following tasks.py yaml topology:
 *   Layer 0: Conv-BN-SiLU  stem (3×3, s=2)
 *   Layer 1: Conv-BN-SiLU  (3×3, s=2)
 *   Layer 2: C2f            (n bottlenecks per scale)
 *   Layer 3: Conv-BN-SiLU  (3×3, s=2)
 *   Layer 4: C2f
 *   Layer 5: Conv-BN-SiLU  (3×3, s=2)
 *   Layer 6: C2f
 *   Layer 7: Conv-BN-SiLU  (3×3, s=2)
 *   Layer 8: C2f
 *   Layer 9: SPPF           (k=5)
 * Produces P3, P4, P5 feature maps for the neck.
 * ========================================================================= */
typedef struct {
    ConvBnAct stem;      /* layer 0: 3→c1, 3×3 s=2                          */
    ConvBnAct conv1;     /* layer 1: c1→c2, 3×3 s=2                         */
    C2f       c2f1;      /* layer 2                                          */
    ConvBnAct conv2;     /* layer 3: c2→c3, 3×3 s=2                         */
    C2f       c2f2;      /* layer 4  (→ P3 output)                           */
    ConvBnAct conv3;     /* layer 5: c3→c4, 3×3 s=2                         */
    C2f       c2f3;      /* layer 6  (→ P4 output)                           */
    ConvBnAct conv4;     /* layer 7: c4→c5, 3×3 s=2                         */
    C2f       c2f4;      /* layer 8                                          */
    SPPF      sppf;      /* layer 9  (→ P5 output)                           */
    /* Channel widths (derived from ModelScale) */
    size_t    c[6];      /* c[0..5]: stem out, c1..c5                        */
    int       n[4];      /* num bottlenecks per C2f                          */
} Backbone;

Backbone backbone_create(size_t in_channels, int num_classes,
                         const ModelScale *scale);
void     backbone_free(Backbone *bb);
/*
 * backbone_forward:
 *   x:  [N, in_channels, H, W]
 *   p3: [N, c[2], H/8,  W/8]
 *   p4: [N, c[3], H/16, W/16]
 *   p5: [N, c[4], H/32, W/32]
 */
void backbone_forward(Backbone *bb, const Tensor *x,
                      Tensor *p3, Tensor *p4, Tensor *p5,
                      int training);

/* =========================================================================
 * Neck — PAN-FPN feature pyramid
 * Translated from the model yaml neck section in tasks.py.
 *   Top-down: P5 → upsample + concat(P4) → C2f → feat_p4
 *             feat_p4 → upsample + concat(P3) → C2f → feat_p3
 *   Bottom-up: feat_p3 → downsample + concat(feat_p4) → C2f → out_p4
 *              out_p4  → downsample + concat(P5) → C2f → out_p5
 * Outputs: [out_p3, out_p4, out_p5] passed to the head.
 * ========================================================================= */
typedef struct {
    /* Top-down path */
    C2f       td_c2f1;   /* after upsample+concat at P4 scale               */
    C2f       td_c2f2;   /* after upsample+concat at P3 scale               */
    /* Bottom-up path */
    ConvBnAct bu_conv1;  /* 3×3 s=2 downsample P3→P4                        */
    C2f       bu_c2f1;   /* after concat at P4 scale                        */
    ConvBnAct bu_conv2;  /* 3×3 s=2 downsample P4→P5                        */
    C2f       bu_c2f2;   /* after concat at P5 scale                        */

    /* Channel sizes */
    size_t    c_p3;      /* output channels at P3 (stride 8)                */
    size_t    c_p4;      /* output channels at P4 (stride 16)               */
    size_t    c_p5;      /* output channels at P5 (stride 32)               */
} Neck;

Neck neck_create(const size_t *backbone_ch, const ModelScale *scale);
void neck_free(Neck *neck);
/*
 * neck_forward:
 *   p3, p4, p5: backbone outputs
 *   out3, out4, out5: neck outputs (caller pre-allocates)
 */
void neck_forward(Neck *neck,
                  const Tensor *p3, const Tensor *p4, const Tensor *p5,
                  Tensor *out3, Tensor *out4, Tensor *out5,
                  int training);

/* =========================================================================
 * DetectionModel — Full YOLOv8 detection model
 * Corresponds to: class DetectionModel(BaseModel) in tasks.py
 * ========================================================================= */
typedef struct {
    Backbone   backbone;
    Neck       neck;
    DetectHead head;
    int        num_classes;
    int        img_size;       /* expected square input side                  */
    ModelScale scale;

    /* For online training: prototype memory buffer                          */
    Tensor     proto_mem;     /* [num_prototypes, C] embeddings               */
    int        proto_labels[256];
    int        proto_count;
    int        proto_capacity;
} DetectionModel;

DetectionModel detmodel_create(int num_classes, int img_size,
                               const ModelScale *scale);
void           detmodel_free(DetectionModel *m);

/*
 * detmodel_forward:
 *   x: [N, C, img_size, img_size]  (C=3 for RGB, C=1 for grayscale)
 *   out_raw: array of 3 pre-allocated Tensors (raw head outputs)
 * Returns nothing; fill out_raw in-place.
 */
void detmodel_forward(DetectionModel *m, const Tensor *x,
                      Tensor *out_raw[3], int training);

/*
 * detmodel_infer:
 *   Run forward + decode + NMS, return DetectionList.
 *   conf_thresh: minimum objectness*cls score.
 *   iou_thresh:  NMS IoU threshold.
 */
DetectionList detmodel_infer(DetectionModel *m, const Tensor *x,
                             float conf_thresh, float iou_thresh);

/* =========================================================================
 * SegmentationModel — YOLOv8-seg
 * ========================================================================= */
typedef struct {
    Backbone    backbone;
    Neck        neck;
    SegmentHead head;
    int         num_classes;
    int         img_size;
    ModelScale  scale;
} SegmentationModel;

SegmentationModel segmodel_create(int num_classes, int img_size,
                                  int num_masks, const ModelScale *scale);
void              segmodel_free(SegmentationModel *m);
void              segmodel_forward(SegmentationModel *m, const Tensor *x,
                                   Tensor *out_raw[3], Tensor *proto_out,
                                   int training);

/* =========================================================================
 * PoseModel — YOLOv8-pose
 * ========================================================================= */
typedef struct {
    Backbone  backbone;
    Neck      neck;
    PoseHead  head;
    int       num_classes;
    int       num_keypoints;
    int       img_size;
    ModelScale scale;
} PoseModel;

PoseModel posemodel_create(int num_classes, int num_keypoints, int img_size,
                           int kpt_has_visibility, const ModelScale *scale);
void      posemodel_free(PoseModel *m);
void      posemodel_forward(PoseModel *m, const Tensor *x,
                            Tensor *out_raw[3], Tensor *kpt_out[3],
                            int training);

/* =========================================================================
 * OBBModel — YOLOv8-obb (oriented bounding boxes)
 * ========================================================================= */
typedef struct {
    Backbone  backbone;
    Neck      neck;
    OBBHead   head;
    int       num_classes;
    int       img_size;
    ModelScale scale;
} OBBModel;

OBBModel obbmodel_create(int num_classes, int img_size,
                         const ModelScale *scale);
void     obbmodel_free(OBBModel *m);
void     obbmodel_forward(OBBModel *m, const Tensor *x,
                          Tensor *out_raw[3], Tensor *angle_out[3],
                          int training);

/* =========================================================================
 * ClassificationModel — YOLOv8-cls
 * ========================================================================= */
typedef struct {
    Backbone      backbone;
    ClassifyHead  head;
    int           num_classes;
    int           img_size;
    ModelScale    scale;
} ClassificationModel;

ClassificationModel clsmodel_create(int num_classes, int img_size,
                                    const ModelScale *scale);
void                clsmodel_free(ClassificationModel *m);
void                clsmodel_forward(ClassificationModel *m, const Tensor *x,
                                     Tensor *logits, int training);

/* =========================================================================
 * Weight I/O — save / load flat binary checkpoint
 * Format: [magic 4B] [num_params 4B] [for each param: size 4B + data 4*size B]
 * ========================================================================= */
int model_save_weights(const DetectionModel *m, const char *path);
int model_load_weights(DetectionModel *m, const char *path);
int model_save_weights_seg(const SegmentationModel *m, const char *path);
int model_load_weights_seg(SegmentationModel *m, const char *path);

/* Count total learnable parameters */
size_t model_count_params(const DetectionModel *m);

#endif /* MODEL_H */
