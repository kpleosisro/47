/*
 * head.h — YOLOv8 detection / segmentation / pose / OBB heads in pure C.
 * Translated from ultralytics/nn/modules/head.py
 *   → Detect, Segment, Pose, OBB, RTDETRDecoder (partial)
 */
#ifndef HEAD_H
#define HEAD_H

#include "tensor.h"
#include "conv.h"
#include "block.h"

/* -------------------------------------------------------------------------
 * Detection output for one image
 * ------------------------------------------------------------------------- */
typedef struct {
    float x1, y1, x2, y2;   /* bounding box in pixel coords (xyxy)          */
    float confidence;        /* objectness * class_score                     */
    int   class_id;
} Detection;

typedef struct {
    Detection *boxes;
    int        num;
    int        capacity;
} DetectionList;

DetectionList detection_list_create(int capacity);
void          detection_list_free(DetectionList *dl);
void          detection_list_push(DetectionList *dl, Detection d);

/* =========================================================================
 * Detect — Anchor-free detection head
 * Corresponds to: class Detect(nn.Module) in head.py
 *
 * Takes feature maps from 3 backbone/neck scales and outputs:
 *   raw: [N, 4*reg_max + num_classes, num_anchors]  per scale
 *   decoded: bounding boxes + class probabilities
 *
 * Architecture per scale:
 *   feat_i → [cv2(3×3)]*2 → concat → cls_output
 *          → [cv3(3×3)]*2 → concat → reg_output
 * ========================================================================= */
#define DETECT_MAX_SCALES 3
#define DETECT_REG_MAX    16   /* DFL bins (reg_max in YOLOv8)               */

typedef struct {
    /* Regression branch: two 3×3 convs per scale */
    ConvBnAct reg_cv[DETECT_MAX_SCALES][2];  /* [scale][conv_idx]            */
    /* Classification branch: two 3×3 convs per scale */
    ConvBnAct cls_cv[DETECT_MAX_SCALES][2];

    /* Final 1×1 conv projections */
    ConvBnAct reg_proj[DETECT_MAX_SCALES];   /* → 4 * reg_max                */
    ConvBnAct cls_proj[DETECT_MAX_SCALES];   /* → num_classes                */

    /* DFL decode layer */
    DFL       dfl;

    /* Config */
    int       num_classes;
    int       num_scales;        /* typically 3                              */
    int       reg_max;           /* DFL bins, default 16                     */
    size_t    stride[DETECT_MAX_SCALES]; /* output strides, e.g. 8, 16, 32  */
    size_t    ch[DETECT_MAX_SCALES];     /* input channels per scale         */

    /* Anchor grid (computed from image size) */
    Tensor    anchor_points;   /* [total_anchors, 2] — (x, y) grid centers   */
    Tensor    stride_tensor;   /* [total_anchors]    — stride per anchor      */
    int       anchors_computed;
} DetectHead;

DetectHead detecthead_create(int num_classes, int num_scales,
                             const size_t *ch_per_scale,
                             const size_t *strides, int reg_max);
void       detecthead_free(DetectHead *h);

/*
 * detecthead_forward:
 *   feats: array of num_scales feature-map Tensors [N, C_i, H_i, W_i]
 *   raw_out: array of num_scales output Tensors (allocated by caller)
 *            each [N, 4*reg_max + num_classes, H_i*W_i]
 */
void detecthead_forward(DetectHead *h, Tensor *feats[],
                        Tensor *raw_out[], int training);

/*
 * detecthead_decode:
 *   Converts raw head outputs to (x, y, w, h, conf, cls_probs).
 *   img_w, img_h: original image dimensions for coordinate scaling.
 *   out_boxes: flat [total_anchors, 4+1+num_classes] tensor
 */
void detecthead_decode(DetectHead *h, Tensor *raw_out[],
                       int img_w, int img_h, Tensor *out_boxes);

/* Compute anchor grid for given image size */
void detecthead_make_anchors(DetectHead *h, int img_h, int img_w);

void detecthead_backward(DetectHead *h, Tensor *grad_raw[],
                         Tensor *grad_feats[],
                         Tensor **grad_params, size_t *num_params);

/* =========================================================================
 * Segment — Instance segmentation head
 * Corresponds to: class Segment(Detect) in head.py
 * Adds prototype masks on top of the Detect head.
 * ========================================================================= */
typedef struct {
    DetectHead detect;     /* inherits full detection head                   */
    Proto      proto;      /* prototype mask generator                       */
    ConvBnAct  mask_cv[DETECT_MAX_SCALES]; /* per-scale mask coeff heads    */
    int        num_masks;  /* number of mask prototypes (default 32)         */
} SegmentHead;

SegmentHead segmenthead_create(int num_classes, int num_scales,
                               const size_t *ch_per_scale,
                               const size_t *strides, int reg_max,
                               int num_masks, size_t proto_c_in);
void        segmenthead_free(SegmentHead *h);
void        segmenthead_forward(SegmentHead *h, Tensor *feats[],
                                Tensor *raw_out[], Tensor *proto_out,
                                int training);

/* =========================================================================
 * Pose — Keypoint estimation head
 * Corresponds to: class Pose(Detect) in head.py
 * Extends Detect with per-anchor keypoint regression.
 * ========================================================================= */
typedef struct {
    DetectHead detect;
    ConvBnAct  kpt_cv[DETECT_MAX_SCALES][2]; /* keypoint branch             */
    ConvBnAct  kpt_proj[DETECT_MAX_SCALES];  /* → num_keypoints * 3         */
    int        num_keypoints;    /* e.g. 17 for COCO body pose               */
    int        kpt_shape[2];     /* [num_keypoints, 3 or 2]                  */
} PoseHead;

PoseHead posehead_create(int num_classes, int num_scales,
                         const size_t *ch_per_scale, const size_t *strides,
                         int reg_max, int num_keypoints, int kpt_has_visibility);
void     posehead_free(PoseHead *h);
void     posehead_forward(PoseHead *h, Tensor *feats[],
                          Tensor *raw_out[], Tensor *kpt_out[], int training);

/* =========================================================================
 * OBB — Oriented Bounding Box head
 * Corresponds to: class OBB(Detect) in head.py
 * Adds one extra channel per anchor for rotation angle (theta).
 * ========================================================================= */
typedef struct {
    DetectHead detect;
    ConvBnAct  angle_cv[DETECT_MAX_SCALES][2];
    ConvBnAct  angle_proj[DETECT_MAX_SCALES];  /* → 1 (angle in radians)    */
} OBBHead;

OBBHead obbhead_create(int num_classes, int num_scales,
                       const size_t *ch_per_scale, const size_t *strides,
                       int reg_max);
void    obbhead_free(OBBHead *h);
void    obbhead_forward(OBBHead *h, Tensor *feats[],
                        Tensor *raw_out[], Tensor *angle_out[], int training);

/* =========================================================================
 * Classify — Image-level classification head
 * Corresponds to: class Classify(nn.Module) in head.py
 * ========================================================================= */
typedef struct {
    ConvBnAct conv;     /* 1×1 conv: c_in → num_classes                     */
    int       num_classes;
} ClassifyHead;

ClassifyHead classifyhead_create(size_t c_in, int num_classes);
void         classifyhead_free(ClassifyHead *h);
void         classifyhead_forward(ClassifyHead *h, const Tensor *x,
                                  Tensor *logits, int training);
void         classifyhead_backward(ClassifyHead *h, const Tensor *grad_logits,
                                   const Tensor *x, Tensor *grad_x,
                                   Tensor *grad_w, Tensor *grad_b);

#endif /* HEAD_H */
