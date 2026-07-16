/*
 * quantize.c — Fixed-point arithmetic engine (INT8 / INT4)
 * ISRO Docking Mission — YOLOv8n on Leon3/SPARC V8
 * Enforces strict fixed-point arithmetic (no floating-point divisions or multiplications in the main inference path)
 */
#include "quantize.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* =========================================================================
 * Fixed-point Conv2d for INT8
 * Uses integer shift scaling (acc * multiplier) >> shift
 * to replace floating-point operations in the hot path.
 * ========================================================================= */
void q8_conv2d(const int8_t *input, const Q8Tensor *weights,
               const float *bias, int8_t *output,
               size_t N, size_t C_in, size_t H, size_t W,
               size_t C_out, size_t Kh, size_t Kw,
               int stride, int padding,
               float input_scale, float output_scale) {
    size_t out_h = (H + (2U * (size_t)padding) - Kh) / (size_t)stride + 1U;
    size_t out_w = (W + (2U * (size_t)padding) - Kw) / (size_t)stride + 1U;
    size_t n, oc, oh, ow, ic, kh, kw;
    int32_t ih, iw;
    int32_t acc;
    int32_t qval;

    /* Pre-compute integer scale factors (fixed-point fraction representation)
     * scale = (input_scale * w_scale) / output_scale
     * Represented as: (multiplier) / (2^16) -> (val * multiplier) >> 16
     */
    for (n = 0U; n < N; ++n) {
        for (oc = 0U; oc < C_out; ++oc) {
            float w_scale = weights->per_channel ? weights->scales[oc] : weights->scales[0];
            float combined_scale = (input_scale * w_scale) / output_scale;
            
            /* Convert floating scale to integer multiplier with 16-bit fractional precision */
            int32_t scale_multiplier = (int32_t)roundf(combined_scale * 65536.0f);
            int32_t bias_fixed = 0;
            if (bias != NULL) {
                bias_fixed = (int32_t)roundf(bias[oc] / output_scale);
            }

            for (oh = 0U; oh < out_h; ++oh) {
                for (ow = 0U; ow < out_w; ++ow) {
                    acc = 0;
                    for (ic = 0U; ic < C_in; ++ic) {
                        for (kh = 0U; kh < Kh; ++kh) {
                            for (kw = 0U; kw < Kw; ++kw) {
                                ih = ((int32_t)oh * stride) + (int32_t)kh - padding;
                                iw = ((int32_t)ow * stride) + (int32_t)kw - padding;
                                if ((ih >= 0) && (ih < (int32_t)H) && (iw >= 0) && (iw < (int32_t)W)) {
                                    acc += (int32_t)input[(n * C_in * H * W) + (ic * H * W) + ((size_t)ih * W) + (size_t)iw]
                                         * (int32_t)weights->data[(oc * C_in * Kh * Kw) + (ic * Kh * Kw) + (kh * Kw) + kw];
                                }
                            }
                        }
                    }

                    /* STRICT FIXED-POINT SCALE CORRECTION: Avoid floating point operations.
                       Multiply by the pre-calculated scaling ratio and shift right by 16 bits. */
                    int32_t scaled_acc = (acc * scale_multiplier) >> 16;
                    qval = scaled_acc + bias_fixed;

                    /* Clamp to signed INT8 bounds */
                    if (qval < -128) { qval = -128; }
                    if (qval >  127) { qval =  127; }
                    output[(n * C_out * out_h * out_w) + (oc * out_h * out_w) + (oh * out_w) + ow] = (int8_t)qval;
                }
            }
        }
    }
}

/* =========================================================================
 * Fixed-point Conv2d for INT4
 * ========================================================================= */
void q4_conv2d(const int8_t *input, const Q4Tensor *weights,
               const float *bias, int8_t *output,
               size_t N, size_t C_in, size_t H, size_t W,
               size_t C_out, size_t Kh, size_t Kw,
               int stride, int padding,
               float input_scale, float output_scale) {
    size_t out_h = (H + (2U * (size_t)padding) - Kh) / (size_t)stride + 1U;
    size_t out_w = (W + (2U * (size_t)padding) - Kw) / (size_t)stride + 1U;
    size_t n, oc, oh, ow, ic, kh, kw;
    int32_t ih, iw;
    int32_t acc;
    int32_t qval;

    for (n = 0U; n < N; ++n) {
        for (oc = 0U; oc < C_out; ++oc) {
            float w_scale = weights->per_channel ? weights->scales[oc] : weights->scales[0];
            float combined_scale = (input_scale * w_scale) / output_scale;
            int32_t scale_multiplier = (int32_t)roundf(combined_scale * 65536.0f);
            int32_t bias_fixed = 0;
            if (bias != NULL) {
                bias_fixed = (int32_t)roundf(bias[oc] / output_scale);
            }

            for (oh = 0U; oh < out_h; ++oh) {
                for (ow = 0U; ow < out_w; ++ow) {
                    acc = 0;
                    for (ic = 0U; ic < C_in; ++ic) {
                        for (kh = 0U; kh < Kh; ++kh) {
                            for (kw = 0U; kw < Kw; ++kw) {
                                ih = ((int32_t)oh * stride) + (int32_t)kh - padding;
                                iw = ((int32_t)ow * stride) + (int32_t)kw - padding;
                                if ((ih >= 0) && (ih < (int32_t)H) && (iw >= 0) && (iw < (int32_t)W)) {
                                    int w_nibble = q4_get(weights, (oc * C_in * Kh * Kw) + (ic * Kh * Kw) + (kh * Kw) + kw);
                                    acc += (int32_t)input[(n * C_in * H * W) + (ic * H * W) + ((size_t)ih * W) + (size_t)iw]
                                         * (int32_t)w_nibble;
                                }
                            }
                        }
                    }

                    int32_t scaled_acc = (acc * scale_multiplier) >> 16;
                    qval = scaled_acc + bias_fixed;

                    if (qval < -128) { qval = -128; }
                    if (qval >  127) { qval =  127; }
                    output[(n * C_out * out_h * out_w) + (oc * out_h * out_w) + (oh * out_w) + ow] = (int8_t)qval;
                }
            }
        }
    }
}

/* Float math fallbacks for quantization config setups */
Q8Tensor q8_quantize_tensor(const Tensor *t, int per_channel) {
    Q8Tensor q;
    size_t C_out, i, c, rest;
    float abs_max, v, scale;
    int32_t qval;

    q.shape[0] = t->shape[0]; q.shape[1] = t->shape[1];
    q.shape[2] = t->shape[2]; q.shape[3] = t->shape[3];
    q.dims = t->dims; q.size = t->size;
    q.per_channel = per_channel;
    q.data = (int8_t *)malloc(t->size * sizeof(int8_t));
    if (!q.data) {
        fprintf(stderr, "q8_quantize_tensor: failed to allocate q.data (%zu)\n", t->size);
        q.size = 0U;
        q.scales = NULL;
        q.zero_points = NULL;
        q.num_channels = 0U;
        return q;
    }

    if (per_channel) {
        C_out = t->shape[0];
        rest  = t->size / C_out;
        q.num_channels = C_out;
        q.scales       = (float *)malloc(C_out * sizeof(float));
        q.zero_points  = (int8_t *)malloc(C_out * sizeof(int8_t));
        if (!q.scales || !q.zero_points) {
            fprintf(stderr, "q8_quantize_tensor: failed to allocate per-channel arrays (%zu)\n", C_out);
            if (q.scales) free(q.scales);
            if (q.zero_points) free(q.zero_points);
            free(q.data);
            q.data = NULL;
            q.size = 0U;
            q.num_channels = 0U;
            return q;
        }
        for (c = 0U; c < C_out; ++c) {
            abs_max = 0.0f;
            for (i = 0U; i < rest; ++i) {
                v = t->data[(c * rest) + i];
                if (v < 0.0f) { v = -v; }
                if (v > abs_max) { abs_max = v; }
            }
            scale = (abs_max > 1e-8f) ? (abs_max / 127.0f) : 1.0f;
            q.scales[c]      = scale;
            q.zero_points[c] = 0;
            for (i = 0U; i < rest; ++i) {
                qval = (int32_t)roundf(t->data[(c * rest) + i] / scale);
                if (qval < -127) { qval = -127; }
                if (qval >  127) { qval =  127; }
                q.data[(c * rest) + i] = (int8_t)qval;
            }
        }
    } else {
        abs_max = 0.0f;
        for (i = 0U; i < t->size; ++i) {
            v = t->data[i]; if (v < 0.0f) { v = -v; }
            if (v > abs_max) { abs_max = v; }
        }
        scale = (abs_max > 1e-8f) ? (abs_max / 127.0f) : 1.0f;
        q.num_channels = 1U;
        q.scales       = (float *)malloc(sizeof(float));
        q.zero_points  = (int8_t *)malloc(sizeof(int8_t));
        if (!q.scales || !q.zero_points) {
            fprintf(stderr, "q8_quantize_tensor: failed to allocate scalar scale/zero_point\n");
            if (q.scales) free(q.scales);
            if (q.zero_points) free(q.zero_points);
            free(q.data);
            q.data = NULL;
            q.size = 0U;
            q.num_channels = 0U;
            return q;
        }
        q.scales[0]      = scale;
        q.zero_points[0] = 0;
        for (i = 0U; i < t->size; ++i) {
            qval = (int32_t)roundf(t->data[i] / scale);
            if (qval < -127) { qval = -127; }
            if (qval >  127) { qval =  127; }
            q.data[i] = (int8_t)qval;
        }
    }
    return q;
}

Tensor q8_dequantize_tensor(const Q8Tensor *q) {
    Tensor t = tensor_create(q->shape[0], q->shape[1], q->shape[2], q->shape[3]);
    size_t i, c, rest, C_out;
    float scale;
    if (q->per_channel) {
        C_out = q->num_channels;
        rest  = q->size / C_out;
        for (c = 0U; c < C_out; ++c) {
            scale = q->scales[c];
            for (i = 0U; i < rest; ++i) {
                t.data[(c * rest) + i] = scale * (float)q->data[(c * rest) + i];
            }
        }
    } else {
        scale = q->scales[0];
        for (i = 0U; i < q->size; ++i) {
            t.data[i] = scale * (float)(q->data[i] - q->zero_points[0]);
        }
    }
    return t;
}

void q8_free(Q8Tensor *q) {
    if (q == NULL) { return; }
    if (q->data != NULL)        { free(q->data);        q->data        = NULL; }
    if (q->scales != NULL)      { free(q->scales);      q->scales      = NULL; }
    if (q->zero_points != NULL) { free(q->zero_points); q->zero_points = NULL; }
    q->size = 0U;
}

void q8_linear(const int8_t *A, const Q8Tensor *B, float *C,
               size_t M, size_t K, size_t N,
               float scale_a, float scale_b) {
    size_t i, j, k;
    int32_t acc;
    for (i = 0U; i < M; ++i) {
        for (j = 0U; j < N; ++j) {
            acc = 0;
            for (k = 0U; k < K; ++k) {
                acc += (int32_t)A[(i * K) + k] * (int32_t)B->data[(k * N) + j];
            }
            C[(i * N) + j] = (float)acc * scale_a * scale_b;
        }
    }
}

void q8_calibrate_update(CalibStats *stats, int layer_idx, const Tensor *act) {
    size_t i;
    float v;
    if ((stats == NULL) || (act == NULL) || (layer_idx >= QUANT_MAX_LAYERS)) { return; }
    if (stats->num_samples == 0) {
        stats->min_val[layer_idx] =  1e30f;
        stats->max_val[layer_idx] = -1e30f;
        stats->abs_max[layer_idx] =  0.0f;
    }
    for (i = 0U; i < act->size; ++i) {
        v = act->data[i];
        if (v < stats->min_val[layer_idx]) { stats->min_val[layer_idx] = v; }
        if (v > stats->max_val[layer_idx]) { stats->max_val[layer_idx] = v; }
        if (v < 0.0f) { v = -v; }
        if (v > stats->abs_max[layer_idx]) { stats->abs_max[layer_idx] = v; }
    }
}

void q8_calibrate_finalize(CalibStats *stats, float *out_scales, int8_t *out_zp) {
    int i;
    for (i = 0; i < stats->num_layers; ++i) {
        float abs_max = stats->abs_max[i];
        out_scales[i] = (abs_max > 1e-8f) ? (abs_max / 127.0f) : 1.0f;
        out_zp[i]     = 0;
    }
}

Q4Tensor q4_quantize_tensor(const Tensor *t, int per_channel) {
    Q4Tensor q;
    size_t i, c, C_out, rest;
    float abs_max, v, scale;
    int ival;

    q.shape[0] = t->shape[0]; q.shape[1] = t->shape[1];
    q.shape[2] = t->shape[2]; q.shape[3] = t->shape[3];
    q.dims         = t->dims;
    q.num_elements = t->size;
    q.packed_bytes = (t->size + 1U) / 2U;
    q.per_channel  = per_channel;
    q.data = (uint8_t *)calloc(q.packed_bytes, sizeof(uint8_t));
    if (!q.data) {
        fprintf(stderr, "q4_quantize_tensor: failed to allocate packed bytes (%zu)\n", q.packed_bytes);
        q.packed_bytes = 0U;
        q.scales = NULL;
        q.num_channels = 0U;
        return q;
    }

    if (per_channel) {
        C_out = t->shape[0];
        rest  = t->size / C_out;
        q.num_channels = C_out;
        q.scales = (float *)malloc(C_out * sizeof(float));
        if (!q.scales) {
            fprintf(stderr, "q4_quantize_tensor: failed to allocate scales (%zu)\n", C_out);
            free(q.data);
            q.data = NULL;
            q.num_channels = 0U;
            q.packed_bytes = 0U;
            return q;
        }
        for (c = 0U; c < C_out; ++c) {
            abs_max = 0.0f;
            for (i = 0U; i < rest; ++i) {
                v = t->data[(c * rest) + i]; if (v < 0.0f) { v = -v; }
                if (v > abs_max) { abs_max = v; }
            }
            scale = (abs_max > 1e-8f) ? (abs_max / 7.0f) : 1.0f;
            q.scales[c] = scale;
            for (i = 0U; i < rest; ++i) {
                ival = (int)roundf(t->data[(c * rest) + i] / scale);
                if (ival < -7) { ival = -7; }
                if (ival >  7) { ival =  7; }
                q4_set(&q, (c * rest) + i, ival);
            }
        }
    } else {
        abs_max = 0.0f;
        for (i = 0U; i < t->size; ++i) {
            v = t->data[i]; if (v < 0.0f) { v = -v; }
            if (v > abs_max) { abs_max = v; }
        }
        scale = (abs_max > 1e-8f) ? (abs_max / 7.0f) : 1.0f;
        q.num_channels = 1U;
        q.scales = (float *)malloc(sizeof(float));
        if (!q.scales) {
            fprintf(stderr, "q4_quantize_tensor: failed to allocate scalar scales\n");
            free(q.data);
            q.data = NULL;
            q.packed_bytes = 0U;
            q.num_channels = 0U;
            return q;
        }
        q.scales[0] = scale;
        for (i = 0U; i < t->size; ++i) {
            ival = (int)roundf(t->data[i] / scale);
            if (ival < -7) { ival = -7; }
            if (ival >  7) { ival =  7; }
            q4_set(&q, i, ival);
        }
    }
    return q;
}

Tensor q4_dequantize_tensor(const Q4Tensor *q) {
    Tensor t = tensor_create(q->shape[0], q->shape[1], q->shape[2], q->shape[3]);
    size_t i, c, rest, C_out;
    float scale;
    if (q->per_channel) {
        C_out = q->num_channels;
        rest  = q->num_elements / C_out;
        for (c = 0U; c < C_out; ++c) {
            scale = q->scales[c];
            for (i = 0U; i < rest; ++i) {
                t.data[(c * rest) + i] = scale * (float)q4_get(q, (c * rest) + i);
            }
        }
    } else {
        scale = q->scales[0];
        for (i = 0U; i < q->num_elements; ++i) {
            t.data[i] = scale * (float)q4_get(q, i);
        }
    }
    return t;
}

void q4_free(Q4Tensor *q) {
    if (q == NULL) { return; }
    if (q->data != NULL)   { free(q->data);   q->data   = NULL; }
    if (q->scales != NULL) { free(q->scales); q->scales = NULL; }
    q->num_elements = 0U; q->packed_bytes = 0U;
}

void q4_conv2d_fp_act(const float *input, const Q4Tensor *weights,
                      const float *bias, float *output,
                      size_t N, size_t C_in, size_t H, size_t W,
                      size_t C_out, size_t Kh, size_t Kw,
                      int stride, int padding) {
    size_t out_h = (H + (2U * (size_t)padding) - Kh) / (size_t)stride + 1U;
    size_t out_w = (W + (2U * (size_t)padding) - Kw) / (size_t)stride + 1U;
    size_t n, oc, oh, ow, ic, kh, kw;
    int32_t ih, iw;
    float acc, w_scale, w_val;

    for (n = 0U; n < N; ++n) {
        for (oc = 0U; oc < C_out; ++oc) {
            w_scale = weights->per_channel ? weights->scales[oc] : weights->scales[0];
            for (oh = 0U; oh < out_h; ++oh) {
                for (ow = 0U; ow < out_w; ++ow) {
                    acc = (bias != NULL) ? bias[oc] : 0.0f;
                    for (ic = 0U; ic < C_in; ++ic) {
                        for (kh = 0U; kh < Kh; ++kh) {
                            for (kw = 0U; kw < Kw; ++kw) {
                                ih = ((int32_t)oh * stride) + (int32_t)kh - padding;
                                iw = ((int32_t)ow * stride) + (int32_t)kw - padding;
                                if ((ih >= 0) && (ih < (int32_t)H) && (iw >= 0) && (iw < (int32_t)W)) {
                                    w_val = w_scale * (float)q4_get(weights, (oc * C_in * Kh * Kw) + (ic * Kh * Kw) + (kh * Kw) + kw);
                                    acc += input[(n * C_in * H * W) + (ic * H * W) + ((size_t)ih * W) + (size_t)iw] * w_val;
                                }
                            }
                        }
                    }
                    output[(n * C_out * out_h * out_w) + (oc * out_h * out_w) + (oh * out_w) + ow] = acc;
                }
            }
        }
    }
}
