/*
 * optimizer.c — SGD and Adam optimizers with online training mode
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 */
#include "optimizer.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

Optimizer optimizer_create(OptimizerType type,
                           Tensor **weights, size_t num_weights,
                           float lr, float momentum, float weight_decay) {
    Optimizer opt;
    size_t i;
    opt.type         = type;
    opt.lr           = lr;
    opt.momentum     = momentum;
    opt.weight_decay = weight_decay;
    opt.beta1        = 0.9f;
    opt.beta2        = 0.999f;
    opt.eps          = 1e-8f;
    opt.grad_clip    = 10.0f;
    opt.step         = 0;
    opt.online_mode  = 0;
    opt.num_groups   = num_weights;
    opt.groups = (ParamGroup *)malloc(num_weights * sizeof(ParamGroup));
    if (opt.groups == NULL) {
        fprintf(stderr, "optimizer_create: failed to allocate groups (%zu)\n", num_weights);
        opt.num_groups = 0;
        return opt;
    }

    for (i = 0; i < num_weights; ++i) {
        opt.groups[i].weight = weights[i];
        opt.groups[i].grad   = tensor_create_like(weights[i]);
        tensor_zero(&opt.groups[i].grad);

        if (type == OPT_ADAM) {
            opt.groups[i].m = tensor_create_like(weights[i]);
            opt.groups[i].v = tensor_create_like(weights[i]);
            tensor_zero(&opt.groups[i].m);
            tensor_zero(&opt.groups[i].v);
        } else {
            /* SGD: m is velocity buffer */
            opt.groups[i].m = tensor_create_like(weights[i]);
            tensor_zero(&opt.groups[i].m);
            /* v unused for SGD */
            opt.groups[i].v.data  = NULL;
            opt.groups[i].v.size  = 0;
            opt.groups[i].v.dims  = 0;
        }
    }
    return opt;
}

void optimizer_free(Optimizer *opt) {
    size_t i;
    if (!opt || !opt->groups) return;
    for (i = 0; i < opt->num_groups; ++i) {
        tensor_free(&opt->groups[i].grad);
        tensor_free(&opt->groups[i].m);
        if (opt->groups[i].v.data) tensor_free(&opt->groups[i].v);
    }
    free(opt->groups);
    opt->groups    = NULL;
    opt->num_groups = 0;
}

void optimizer_set_lr(Optimizer *opt, float lr) { opt->lr = lr; }

void optimizer_zero_grad(Optimizer *opt) {
    size_t i;
    if (!opt) return;
    for (i = 0; i < opt->num_groups; ++i)
        tensor_zero(&opt->groups[i].grad);
}

void optimizer_enable_online(Optimizer *opt) {
    if (opt) opt->online_mode = 1;
}

void optimizer_accumulate_grad(Optimizer *opt, size_t group_idx,
                               const Tensor *grad) {
    if (!opt || group_idx >= opt->num_groups) return;
    tensor_add_inplace(&opt->groups[group_idx].grad, grad);
}

/* SGD with momentum and weight decay */
void optimizer_step_sgd(Optimizer *opt) {
    size_t i, j;
    ParamGroup *g;
    float *w, *vel, *grad;
    float wd = opt->weight_decay;
    float lr = opt->lr;
    float mom = opt->momentum;

    for (i = 0; i < opt->num_groups; ++i) {
        g    = &opt->groups[i];
        w    = g->weight->data;
        vel  = g->m.data;
        grad = g->grad.data;

        for (j = 0; j < g->weight->size; ++j) {
            /* weight decay: effective gradient */
            float gv = grad[j] + wd * w[j];
            /* momentum velocity update: v = mom*v + g */
            vel[j] = mom * vel[j] + gv;
            /* weight update: w -= lr * v */
            w[j] -= lr * vel[j];
        }
    }
}

/* Adam with bias correction */
void optimizer_step_adam(Optimizer *opt) {
    size_t i, j;
    ParamGroup *g;
    float *w, *m, *v_buf, *grad;
    float beta1 = opt->beta1, beta2 = opt->beta2;
    float eps   = opt->eps,   lr    = opt->lr;
    float wd    = opt->weight_decay;
    int   t     = opt->step + 1; /* 1-indexed */
    float bc1   = 1.0f - powf(beta1, (float)t);
    float bc2   = 1.0f - powf(beta2, (float)t);

    for (i = 0; i < opt->num_groups; ++i) {
        g     = &opt->groups[i];
        w     = g->weight->data;
        m     = g->m.data;
        v_buf = g->v.data;
        grad  = g->grad.data;

        for (j = 0; j < g->weight->size; ++j) {
            float gv = grad[j] + wd * w[j];
            m[j]     = beta1 * m[j] + (1.0f - beta1) * gv;
            v_buf[j] = beta2 * v_buf[j] + (1.0f - beta2) * gv * gv;
            float m_hat = m[j]     / bc1;
            float v_hat = v_buf[j] / bc2;
            w[j] -= lr * m_hat / (sqrtf(v_hat) + eps);
        }
    }
}

void optimizer_step(Optimizer *opt) {
    if (!opt) return;
    if (opt->grad_clip > 0.0f)
        optimizer_clip_grad_norm(opt, opt->grad_clip);
    if (opt->type == OPT_ADAM)
        optimizer_step_adam(opt);
    else
        optimizer_step_sgd(opt);
    opt->step++;
    optimizer_zero_grad(opt);
}

float optimizer_clip_grad_norm(Optimizer *opt, float max_norm) {
    size_t i, j;
    float total_norm = 0.0f, scale, v;
    for (i = 0; i < opt->num_groups; ++i)
        for (j = 0; j < opt->groups[i].grad.size; ++j) {
            v = opt->groups[i].grad.data[j];
            total_norm += v * v;
        }
    total_norm = sqrtf(total_norm);
    if (total_norm > max_norm && total_norm > 1e-8f) {
        scale = max_norm / total_norm;
        for (i = 0; i < opt->num_groups; ++i)
            tensor_mul_scalar(&opt->groups[i].grad, scale);
    }
    return total_norm;
}

/* =========================================================================
 * Cosine LR scheduler with linear warmup
 * ========================================================================= */
CosineScheduler cosine_scheduler_create(float base_lr, float min_lr,
                                        int warmup_steps, int total_steps) {
    CosineScheduler s;
    s.base_lr      = base_lr;
    s.min_lr       = min_lr;
    s.warmup_steps = warmup_steps;
    s.total_steps  = total_steps;
    return s;
}

float cosine_scheduler_get_lr(const CosineScheduler *s, int step) {
    if (step < s->warmup_steps) {
        /* linear warmup from 0 to base_lr */
        return s->base_lr * (float)(step + 1) / (float)(s->warmup_steps);
    } else {
        /* cosine decay from base_lr to min_lr */
        int decay_steps = s->total_steps - s->warmup_steps;
        int progress    = step - s->warmup_steps;
        if (decay_steps <= 0) return s->min_lr;
        float cos_val = cosf(3.14159265f * (float)progress / (float)decay_steps);
        return s->min_lr + 0.5f * (s->base_lr - s->min_lr) * (1.0f + cos_val);
    }
}
