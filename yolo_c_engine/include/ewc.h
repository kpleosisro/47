/*
 * ewc.h — Elastic Weight Consolidation (EWC) to prevent catastrophic forgetting
 */
#ifndef EWC_H
#define EWC_H

#include "model.h"
#include "data_loader.h"

typedef struct {
    Tensor *fisher;     /* Fisher information diagonal per parameter */
    Tensor *theta_star; /* Optimal parameters at consolidation time */
    size_t  num_params;
    float   lambda;     /* EWC penalty strength */
} EWC;

EWC  ewc_create(size_t num_params, float lambda);
void ewc_free(EWC *e);
void ewc_consolidate(EWC *e, DetectionModel *m, Dataset *calib, int n_samples);
float ewc_penalty(const EWC *e, Tensor **current_params, size_t num_params);
void ewc_add_penalty_grad(const EWC *e, Tensor **current_params, Tensor **grads, size_t num_params);

#endif /* EWC_H */
