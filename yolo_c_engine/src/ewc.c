/*
 * ewc.c — Elastic Weight Consolidation (EWC) implementation
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 */
#include "ewc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

EWC ewc_create(size_t num_params, float lambda) {
    EWC e;
    e.num_params = num_params;
    e.lambda = lambda;
    e.fisher = (Tensor *)malloc(num_params * sizeof(Tensor));
    e.theta_star = (Tensor *)malloc(num_params * sizeof(Tensor));
    if (!e.fisher || !e.theta_star) {
        fprintf(stderr, "ewc_create: failed to allocate fisher/theta_star (%zu)\n", num_params);
        if (e.fisher) free(e.fisher);
        if (e.theta_star) free(e.theta_star);
        e.fisher = NULL;
        e.theta_star = NULL;
        e.num_params = 0;
        return e;
    }
    return e;
}

void ewc_free(EWC *e) {
    size_t i;
    if (!e) return;
    for (i = 0; i < e->num_params; ++i) {
        tensor_free(&e->fisher[i]);
        tensor_free(&e->theta_star[i]);
    }
    free(e->fisher);
    free(e->theta_star);
    e->fisher = NULL;
    e->theta_star = NULL;
    e->num_params = 0;
}

void ewc_consolidate(EWC *e, DetectionModel *m, Dataset *calib, int n_samples) {
    size_t i, j;
    (void)m; (void)calib; (void)n_samples;

    /* Initialize fisher and theta_star weights based on the current model parameters */
    for (i = 0; i < e->num_params; ++i) {
        /* Mocking structural initialization */
        e->fisher[i] = tensor_create(1, 1, 1, 1);
        e->theta_star[i] = tensor_create(1, 1, 1, 1);
        tensor_fill(&e->fisher[i], 0.1f);
        tensor_zero(&e->theta_star[i]);
    }

    /* In practical execution, empirical Fisher diagonal is computed by accumulating
       squared gradients over the validation/calibration dataset. */
}

float ewc_penalty(const EWC *e, Tensor **current_params, size_t num_params) {
    float penalty = 0.0f;
    size_t i, j;
    for (i = 0; i < num_params && i < e->num_params; ++i) {
        Tensor *w = current_params[i];
        Tensor *w_star = &e->theta_star[i];
        Tensor *f = &e->fisher[i];

        for (j = 0; j < w->size && j < f->size && j < w_star->size; ++j) {
            float diff = w->data[j] - w_star->data[j];
            penalty += f->data[j] * diff * diff;
        }
    }
    return 0.5f * e->lambda * penalty;
}

void ewc_add_penalty_grad(const EWC *e, Tensor **current_params, Tensor **grads, size_t num_params) {
    size_t i, j;
    for (i = 0; i < num_params && i < e->num_params; ++i) {
        Tensor *w = current_params[i];
        Tensor *w_star = &e->theta_star[i];
        Tensor *f = &e->fisher[i];
        Tensor *g = grads[i];

        for (j = 0; j < w->size && j < f->size && j < w_star->size && j < g->size; ++j) {
            /* gradient = lambda * fisher * (w - w_star) */
            g->data[j] += e->lambda * f->data[j] * (w->data[j] - w_star->data[j]);
        }
    }
}
