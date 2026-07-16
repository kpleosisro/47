/*
 * data_loader.h — YOLO label parser, PGM loader, resizing, augmentations
 */
#ifndef DATA_LOADER_H
#define DATA_LOADER_H

#include "tensor.h"
#include "loss.h"

typedef struct {
    Tensor image;
    GroundTruth *labels;
    int num_labels;
} Sample;

typedef struct {
    Sample *samples;
    int count;
    int capacity;
    char img_dir[256];
    char label_dir[256];
} Dataset;

Dataset dataset_create_from_dir(const char *img_dir, const char *label_dir);
void dataset_free(Dataset *d);
Sample sample_load(const char *pgm_path, const char *label_path);
void sample_free(Sample *s);

Tensor load_pgm(const char *path);
void normalize_image(Tensor *t);
void resize_image(const Tensor *src, Tensor *dst, int out_h, int out_w);
void letterbox(const Tensor *src, Tensor *dst, int target_size);

/* Data Augmentations */
void augment_hflip(Tensor *img, GroundTruth *labels, int num_labels);
void augment_vflip(Tensor *img, GroundTruth *labels, int num_labels);
void augment_brightness(Tensor *img, float delta);
void augment_noise(Tensor *img, float std);

Dataset dataset_shuffle(Dataset *d, unsigned int seed);
void dataset_split(const Dataset *d, float train_ratio, Dataset *train, Dataset *val);

/* Live stream Ring Buffer */
typedef struct {
    Tensor *ring;
    int head;
    int tail;
    int capacity;
} FrameBuffer;

FrameBuffer framebuffer_create(int capacity, int H, int W);
void framebuffer_push(FrameBuffer *fb, const Tensor *frame);
int  framebuffer_pop(FrameBuffer *fb, Tensor *out);
void framebuffer_free(FrameBuffer *fb);

#endif /* DATA_LOADER_H */
