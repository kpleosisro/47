/*
 * trainer.h — YOLOv8 batch and online training interface + prototype memories
 */
#ifndef TRAINER_H
#define TRAINER_H

#include "model.h"
#include "optimizer.h"
#include "ewc.h"
#include "data_loader.h"

typedef struct {
    float lr;
    float momentum;
    float weight_decay;
    int epochs;
    int batch_size;
    int online_mode;
    int use_ewc;
    float warmup_epochs;
    float conf_thresh;
    float iou_thresh_nms;
    float iou_thresh_eval;
    int img_size;
    int save_period;
    char save_dir[256];
    char run_name[64];
} TrainConfig;

TrainConfig trainconfig_default(int num_classes, int img_size);

typedef struct {
    float loss;
    float box_loss;
    float cls_loss;
    float dfl_loss;
    float val_map50;
    float val_map50_95;
    int epoch;
} EpochResult;

void trainer_run(DetectionModel *m, const TrainConfig *cfg,
                 Dataset *train, Dataset *val, EWC *ewc);

EpochResult trainer_online_step(DetectionModel *m, const TrainConfig *cfg,
                                const Tensor *frame, const GroundTruth *labels,
                                int num_labels, Optimizer *opt, EWC *ewc,
                                CosineScheduler *sched, int step);

MeanAP trainer_evaluate(DetectionModel *m, const TrainConfig *cfg, Dataset *val);

void prototype_store(DetectionModel *m, const Tensor *embedding, int class_id);
int  prototype_nearest(const DetectionModel *m, const Tensor *embedding, float *out_dist);

#endif /* TRAINER_H */
