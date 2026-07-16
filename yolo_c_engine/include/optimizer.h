/*
 * optimizer.h — SGD / Adam optimizers with online (instantaneous) training mode.
 * Online mode: update weights after EVERY SINGLE SAMPLE — no batch needed.
 */
#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "tensor.h"
#include <stddef.h>

/* -------------------------------------------------------------------------
 * Optimizer types
 * ------------------------------------------------------------------------- */
typedef enum {
    OPT_SGD  = 0,
    OPT_ADAM = 1
} OptimizerType;

/* -------------------------------------------------------------------------
 * Parameter group: one weight tensor + its gradient + Adam moments
 * ------------------------------------------------------------------------- */
typedef struct {
    Tensor *weight;    /* pointer to the actual weight in the model          */
    Tensor  grad;      /* accumulated gradient (same shape as weight)        */
    Tensor  m;         /* Adam first moment  (only allocated for OPT_ADAM)  */
    Tensor  v;         /* Adam second moment (only allocated for OPT_ADAM)  */
} ParamGroup;

/* -------------------------------------------------------------------------
 * Optimizer state
 * ------------------------------------------------------------------------- */
typedef struct {
    OptimizerType type;
    float         lr;            /* learning rate                            */
    float         momentum;      /* SGD momentum coefficient (0.9 default)   */
    float         weight_decay;  /* L2 regularization coefficient            */
    float         beta1;         /* Adam beta1 (0.9)                         */
    float         beta2;         /* Adam beta2 (0.999)                       */
    float         eps;           /* Adam epsilon (1e-8)                      */
    float         grad_clip;     /* gradient clipping norm (0 = disabled)    */
    int           step;          /* current optimizer step count             */

    ParamGroup   *groups;        /* array of parameter groups                */
    size_t        num_groups;    /* length of groups array                   */

    /* Online / instantaneous mode */
    int           online_mode;   /* 1 = single-sample update, no batch accum */
} Optimizer;

/* -------------------------------------------------------------------------
 * Velocity buffer (for SGD momentum)
 * ------------------------------------------------------------------------- */
typedef struct {
    Tensor *velocities;   /* one per param group                            */
    size_t  num;
} MomentumBuffer;

/* --- Construction ---------------------------------------------------------- */
/*
 * optimizer_create: allocate optimizer for a list of weight tensors.
 *   weights[i] must remain valid for the lifetime of the optimizer.
 *   For OPT_ADAM, m and v buffers are allocated automatically.
 */
Optimizer optimizer_create(OptimizerType type,
                           Tensor **weights, size_t num_weights,
                           float lr, float momentum, float weight_decay);

void optimizer_free(Optimizer *opt);

/* --- Configuration helpers ------------------------------------------------- */
void optimizer_set_lr(Optimizer *opt, float lr);
void optimizer_zero_grad(Optimizer *opt);      /* zero all grad buffers       */
void optimizer_enable_online(Optimizer *opt);  /* enable single-sample mode   */

/* --- Gradient accumulation ------------------------------------------------- */
/*
 * optimizer_accumulate_grad: add grad tensor into group[i]'s gradient buffer.
 * Call this after each backward pass.
 */
void optimizer_accumulate_grad(Optimizer *opt, size_t group_idx,
                               const Tensor *grad);

/* --- Weight update --------------------------------------------------------- */
/*
 * optimizer_step: apply one optimizer update using accumulated gradients.
 * In online_mode this should be called after EVERY sample.
 * In batch mode, call after accumulating gradients over the full batch.
 */
void optimizer_step(Optimizer *opt);

/* SGD step (exposed for direct use) */
void optimizer_step_sgd(Optimizer *opt);

/* Adam step (exposed for direct use) */
void optimizer_step_adam(Optimizer *opt);

/* --- Gradient clipping ----------------------------------------------------- */
/* Clips all gradients so that global L2 norm <= max_norm. */
float optimizer_clip_grad_norm(Optimizer *opt, float max_norm);

/* -------------------------------------------------------------------------
 * Learning-rate schedulers
 * ------------------------------------------------------------------------- */
typedef struct {
    float base_lr;
    float min_lr;
    int   warmup_steps;    /* linear warmup from 0 to base_lr               */
    int   total_steps;     /* cosine decay from base_lr to min_lr           */
} CosineScheduler;

CosineScheduler cosine_scheduler_create(float base_lr, float min_lr,
                                        int warmup_steps, int total_steps);
float cosine_scheduler_get_lr(const CosineScheduler *sched, int step);

#endif /* OPTIMIZER_H */
