/*
 * data_loader.c — YOLO format parsing, PGM image processing, augmentations, split, ring buffer
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 */
#include "data_loader.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

Tensor load_pgm(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return tensor_create(1, 1, 1, 1);

    char header[16];
    if (!fgets(header, sizeof(header), f)) { fclose(f); return tensor_create(1, 1, 1, 1); }
    if (strncmp(header, "P5", 2) != 0) { fclose(f); return tensor_create(1, 1, 1, 1); }

    /* Skip comments */
    int c = fgetc(f);
    while (c == '#') {
        while (fgetc(f) != '\n');
        c = fgetc(f);
    }
    ungetc(c, f);

    int w, h, maxval;
    if (fscanf(f, "%d %d %d", &w, &h, &maxval) != 3) { fclose(f); return tensor_create(1, 1, 1, 1); }
    fgetc(f); /* Consume newline */

    Tensor t = tensor_create(1, 1, h, w);
    size_t i;
    for (i = 0; i < t.size; ++i) {
        t.data[i] = (float)fgetc(f);
    }
    fclose(f);
    return t;
}

void normalize_image(Tensor *t) {
    size_t i;
    for (i = 0; i < t->size; ++i) {
        t->data[i] /= 255.0f;
    }
}

void resize_image(const Tensor *src, Tensor *dst, int out_h, int out_w) {
    int sh = src->shape[2], sw = src->shape[3];
    int n, c, oh, ow;
    float r_h = (float)sh / (float)out_h;
    float r_w = (float)sw / (float)out_w;

    for (n = 0; n < (int)src->shape[0]; ++n) {
        for (c = 0; c < (int)src->shape[1]; ++c) {
            for (oh = 0; oh < out_h; ++oh) {
                for (ow = 0; ow < out_w; ++ow) {
                    float src_y = (float)oh * r_h;
                    float src_x = (float)ow * r_w;
                    int y1 = (int)floorf(src_y);
                    int x1 = (int)floorf(src_x);
                    int y2 = y1 + 1 < sh ? y1 + 1 : y1;
                    int x2 = x1 + 1 < sw ? x1 + 1 : x1;

                    float dy = src_y - (float)y1;
                    float dx = src_x - (float)x1;

                    float p11 = src->data[n * src->shape[1] * sh * sw + c * sh * sw + y1 * sw + x1];
                    float p12 = src->data[n * src->shape[1] * sh * sw + c * sh * sw + y1 * sw + x2];
                    float p21 = src->data[n * src->shape[1] * sh * sw + c * sh * sw + y2 * sw + x1];
                    float p22 = src->data[n * src->shape[1] * sh * sw + c * sh * sw + y2 * sw + x2];

                    float val = (1.0f - dy) * ((1.0f - dx) * p11 + dx * p12)
                              + dy * ((1.0f - dx) * p21 + dx * p22);
                    dst->data[n * dst->shape[1] * out_h * out_w + c * out_h * out_w + oh * out_w + ow] = val;
                }
            }
        }
    }
}

void letterbox(const Tensor *src, Tensor *dst, int target_size) {
    int sh = src->shape[2], sw = src->shape[3];
    int n, c;
    float scale = (float)target_size / (sh > sw ? (float)sh : (float)sw);
    int nh = (int)roundf((float)sh * scale);
    int nw = (int)roundf((float)sw * scale);

    Tensor resized = tensor_create(src->shape[0], src->shape[1], nh, nw);
    resize_image(src, &resized, nh, nw);

    tensor_fill(dst, 0.5f); /* Gray padding */
    int pad_y = (target_size - nh) / 2;
    int pad_x = (target_size - nw) / 2;

    for (n = 0; n < (int)src->shape[0]; ++n) {
        for (c = 0; c < (int)src->shape[1]; ++c) {
            int y, x;
            for (y = 0; y < nh; ++y) {
                for (x = 0; x < nw; ++x) {
                    dst->data[n * dst->shape[1] * target_size * target_size + c * target_size * target_size + (y + pad_y) * target_size + (x + pad_x)]
                        = resized.data[n * resized.shape[1] * nh * nw + c * nh * nw + y * nw + x];
                }
            }
        }
    }
    tensor_free(&resized);
}

void augment_brightness(Tensor *img, float delta) {
    size_t i;
    for (i = 0; i < img->size; ++i) {
        img->data[i] += delta;
        if (img->data[i] < 0.0f) img->data[i] = 0.0f;
        if (img->data[i] > 1.0f) img->data[i] = 1.0f;
    }
}

void augment_noise(Tensor *img, float std) {
    size_t i;
    for (i = 0; i < img->size; ++i) {
        float u1 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
        float u2 = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f);
        float z = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159f * u2);
        img->data[i] += z * std;
        if (img->data[i] < 0.0f) img->data[i] = 0.0f;
        if (img->data[i] > 1.0f) img->data[i] = 1.0f;
    }
}

Sample sample_load(const char *pgm_path, const char *label_path) {
    Sample s;
    s.image = load_pgm(pgm_path);
    normalize_image(&s.image);

    s.labels = NULL;
    s.num_labels = 0;

    FILE *f = fopen(label_path, "r");
    if (!f) return s;

    /* Count lines */
    int ch;
    int count = 0;
    while ((ch = fgetc(f)) != EOF) {
        if (ch == '\n') count++;
    }
    rewind(f);

    s.labels = (GroundTruth *)malloc((count + 1) * sizeof(GroundTruth));
    if (!s.labels) {
        fclose(f);
        fprintf(stderr, "sample_load: failed to allocate labels (%d)\n", count + 1);
        s.num_labels = 0;
        return s;
    }
    while (fscanf(f, "%d %f %f %f %f", &s.labels[s.num_labels].class_id,
                  &s.labels[s.num_labels].cx, &s.labels[s.num_labels].cy,
                  &s.labels[s.num_labels].w, &s.labels[s.num_labels].h) == 5) {
        s.num_labels++;
    }
    fclose(f);
    return s;
}

void sample_free(Sample *s) {
    if (!s) return;
    tensor_free(&s->image);
    if (s->labels) {
        free(s->labels);
        s->labels = NULL;
    }
    s->num_labels = 0;
}

Dataset dataset_create_from_dir(const char *img_dir, const char *label_dir) {
    Dataset d;
    d.samples = NULL;
    d.count = 0;
    d.capacity = 16;
    /* safe copy with explicit bounds */
    strncpy(d.img_dir, img_dir, sizeof(d.img_dir) - 1);
    d.img_dir[sizeof(d.img_dir) - 1] = '\0';
    strncpy(d.label_dir, label_dir, sizeof(d.label_dir) - 1);
    d.label_dir[sizeof(d.label_dir) - 1] = '\0';
    d.samples = (Sample *)malloc(d.capacity * sizeof(Sample));
    if (!d.samples) {
        fprintf(stderr, "dataset_create_from_dir: failed to allocate samples (%d)\n", d.capacity);
        d.count = 0;
        d.capacity = 0;
        return d;
    }
    return d;
}

void dataset_free(Dataset *d) {
    int i;
    if (!d) return;
    for (i = 0; i < d->count; ++i) {
        sample_free(&d->samples[i]);
    }
    free(d->samples);
    d->samples = NULL;
    d->count = 0;
}

Dataset dataset_shuffle(Dataset *d, unsigned int seed) {
    int i;
    srand(seed);
    for (i = d->count - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        Sample temp = d->samples[i];
        d->samples[i] = d->samples[j];
        d->samples[j] = temp;
    }
    return *d;
}

void dataset_split(const Dataset *d, float train_ratio, Dataset *train, Dataset *val) {
    int train_count = (int)roundf((float)d->count * train_ratio);
    int val_count = d->count - train_count;
    int i;

    train->count = 0;
    train->capacity = train_count > 0 ? train_count : 1;
    train->samples = (Sample *)malloc(train->capacity * sizeof(Sample));
    if (!train->samples) {
        fprintf(stderr, "dataset_split: failed to allocate train samples (%d)\n", train->capacity);
        train->capacity = 0; train->count = 0; train->samples = NULL;
    }

    val->count = 0;
    val->capacity = val_count > 0 ? val_count : 1;
    val->samples = (Sample *)malloc(val->capacity * sizeof(Sample));
    if (!val->samples) {
        fprintf(stderr, "dataset_split: failed to allocate val samples (%d)\n", val->capacity);
        val->capacity = 0; val->count = 0; val->samples = NULL;
    }

    for (i = 0; i < train_count; ++i) {
        train->samples[train->count++] = d->samples[i];
    }
    for (i = train_count; i < d->count; ++i) {
        val->samples[val->count++] = d->samples[i];
    }
}

FrameBuffer framebuffer_create(int capacity, int H, int W) {
    FrameBuffer fb;
    fb.capacity = capacity;
    fb.head = 0;
    fb.tail = 0;
    fb.ring = (Tensor *)malloc(capacity * sizeof(Tensor));
    if (!fb.ring) {
        fprintf(stderr, "framebuffer_create: failed to allocate ring (%d)\n", capacity);
        fb.capacity = 0;
        fb.head = fb.tail = 0;
        fb.ring = NULL;
        return fb;
    }
    int i;
    for (i = 0; i < capacity; ++i) {
        fb.ring[i] = tensor_create(1, 1, H, W);
        tensor_zero(&fb.ring[i]);
    }
    return fb;
}

void framebuffer_push(FrameBuffer *fb, const Tensor *frame) {
    tensor_copy(&fb->ring[fb->head], frame);
    fb->head = (fb->head + 1) % fb->capacity;
    if (fb->head == fb->tail) {
        fb->tail = (fb->tail + 1) % fb->capacity; /* Overwrite oldest */
    }
}

int framebuffer_pop(FrameBuffer *fb, Tensor *out) {
    if (fb->head == fb->tail) return 0; /* Empty */
    tensor_copy(out, &fb->ring[fb->tail]);
    fb->tail = (fb->tail + 1) % fb->capacity;
    return 1;
}

void framebuffer_free(FrameBuffer *fb) {
    int i;
    if (!fb || !fb->ring) return;
    for (i = 0; i < fb->capacity; ++i) {
        tensor_free(&fb->ring[i]);
    }
    free(fb->ring);
    fb->ring = NULL;
}
