/*
 * nms.h — Non-Maximum Suppression for YOLOv8n
 */
#ifndef NMS_H
#define NMS_H
#include <stddef.h>

typedef struct { float x1,y1,x2,y2,score; int class_id; } BoxScore;

int   nms_filter(BoxScore *boxes, int num, float iou_thresh, float conf_thresh,
                 BoxScore *out, int max_out);
float box_iou(const BoxScore *a, const BoxScore *b);
void  xywh_to_xyxy(float cx,float cy,float w,float h,float*x1,float*y1,float*x2,float*y2);
void  xyxy_to_xywh(float x1,float y1,float x2,float y2,float*cx,float*cy,float*w,float*h);
#endif
