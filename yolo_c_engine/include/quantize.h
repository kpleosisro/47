/*
 * quantize.h — INT8 and INT4 quantization for YOLOv8n on Leon3/SPARC V8
 *
 * Supports:
 *   - Symmetric INT8: weight in [-127,127], activations in [-128,127]
 *   - Symmetric INT4: weight in [-7,7] packed 2 per byte
 *   - Per-tensor and per-channel (more accurate) quantization
 *   - Post-training quantization (PTQ) with calibration
 *   - Quantization-aware training (QAT) forward pass
 *
 * INT4 packing convention:
 *   byte[i] = (hi_nibble << 4) | (lo_nibble & 0x0F)
 *   element 2k   → lo nibble of byte[k]
 *   element 2k+1 → hi nibble of byte[k]
 */
#ifndef QUANTIZE_H
#define QUANTIZE_H

#include "tensor.h"
#include <stdint.h>
#include <stddef.h>

/* =========================================================================
 * Quantization precision
 * ========================================================================= */
typedef enum {
    QUANT_INT8 = 8,
    QUANT_INT4 = 4
} QuantBits;

/* =========================================================================
 * INT8 Quantized Tensor (already in tensor.h as TensorQ8, extended here)
 * Per-channel scale: one scale per output channel (more accurate for weights)
 * ========================================================================= */
typedef struct {
    int8_t  *data;          /* signed 8-bit values                           */
    float   *scales;        /* per-channel scales, length = num_channels      */
    int8_t  *zero_points;   /* per-channel zero points                        */
    size_t   num_channels;  /* number of scales (1 = per-tensor)             */
    size_t   shape[4];
    size_t   size;          /* total elements                                 */
    int      dims;
    int      per_channel;   /* 1 = per-channel, 0 = per-tensor               */
} Q8Tensor;

/* =========================================================================
 * INT4 Quantized Tensor
 * Weights packed 2 elements per byte.
 * Symmetric: scale only, zero_point = 0, range [-7, 7]
 * ========================================================================= */
typedef struct {
    uint8_t *data;          /* packed nibbles: 2 INT4 values per byte         */
    float   *scales;        /* per-channel or per-tensor scales               */
    size_t   num_channels;
    size_t   shape[4];
    size_t   num_elements;  /* unpacked element count                         */
    size_t   packed_bytes;  /* = ceil(num_elements / 2)                       */
    int      dims;
    int      per_channel;
} Q4Tensor;

/* =========================================================================
 * Quantized convolution layer (holds both INT8 and INT4 variants)
 * ========================================================================= */
typedef struct {
    QuantBits  bits;
    union {
        Q8Tensor q8;
        Q4Tensor q4;
    } weight;
    float   *bias_fp32;    /* bias kept in float32 (minimal memory overhead)  */
    size_t   num_bias;
    float    act_scale;    /* activation quantization scale (post-relu/silu)  */
    int8_t   act_zp;       /* activation zero-point                           */
} QuantConvLayer;

/* =========================================================================
 * Full quantized model state
 * ========================================================================= */
typedef struct {
    QuantBits  weight_bits;    /* INT8 or INT4 for all weight tensors          */
    int        act_bits;       /* activation bits (always 8 for activations)  */
    float     *layer_scales;   /* per-layer activation scale, [num_layers]    */
    int8_t    *layer_zp;       /* per-layer activation zero-point             */
    int        num_layers;
    int        calibrated;     /* 1 = calibration done, ready to quantize     */
} QuantConfig;

/* =========================================================================
 * Calibration context — records activation statistics across calib images
 * ========================================================================= */
#define QUANT_MAX_LAYERS 64
typedef struct {
    float    min_val[QUANT_MAX_LAYERS];
    float    max_val[QUANT_MAX_LAYERS];
    float    abs_max[QUANT_MAX_LAYERS];
    int      num_layers;
    int      num_samples;
} CalibStats;

/* =========================================================================
 * INT8 API
 * ========================================================================= */

/*
 * q8_quantize_tensor: float32 → INT8
 *   per_channel=0: single scale from max(|data|)
 *   per_channel=1: one scale per output channel (dim 0)
 */
Q8Tensor q8_quantize_tensor(const Tensor *t, int per_channel);

/*
 * q8_dequantize_tensor: INT8 → float32
 */
Tensor q8_dequantize_tensor(const Q8Tensor *q);

/*
 * q8_free: free data and scales
 */
void q8_free(Q8Tensor *q);

/*
 * q8_conv2d: INT8 convolution with INT32 accumulator.
 *   weights: Q8Tensor [C_out, C_in, Kh, Kw]
 *   input:   int8 buffer [N, C_in, H, W]
 *   output:  int32 buffer (requantized to int8 after bias+scale)
 *   out_scale: scale for output requantization
 */
void q8_conv2d(const int8_t *input, const Q8Tensor *weights,
               const float *bias, int8_t *output,
               size_t N, size_t C_in, size_t H, size_t W,
               size_t C_out, size_t Kh, size_t Kw,
               int stride, int padding,
               float input_scale, float output_scale);

/*
 * q8_linear: INT8 matrix multiply (for fully-connected / head projection)
 *   A: [M, K] INT8,  B: [K, N] INT8,  C: [M, N] float32 output
 */
void q8_linear(const int8_t *A, const Q8Tensor *B, float *C,
               size_t M, size_t K, size_t N,
               float scale_a, float scale_b);

/* Calibrate one activation tensor: update CalibStats for layer_idx */
void q8_calibrate_update(CalibStats *stats, int layer_idx, const Tensor *act);

/* After all calibration images, compute final scale/zp for each layer */
void q8_calibrate_finalize(CalibStats *stats, float *out_scales, int8_t *out_zp);

/* =========================================================================
 * INT4 API
 * ========================================================================= */

/*
 * q4_quantize_tensor: float32 → INT4 packed
 *   Symmetric: values clamped to [-7,7] after scaling by max(|data|)/7
 *   per_channel=1: per output channel (more accurate for weight quantization)
 */
Q4Tensor q4_quantize_tensor(const Tensor *t, int per_channel);

/*
 * q4_dequantize_tensor: INT4 → float32
 */
Tensor q4_dequantize_tensor(const Q4Tensor *q);

/*
 * q4_free: free packed data and scales
 */
void q4_free(Q4Tensor *q);

/*
 * q4_get: unpack element at linear index i → signed 4-bit in [-7,7]
 */
static inline int q4_get(const Q4Tensor *q, size_t i) {
    uint8_t byte = q->data[i >> 1];
    int nibble = (i & 1) ? ((int)(byte >> 4)) : ((int)(byte & 0x0F));
    /* sign-extend 4-bit: range [0,15] → signed [-8,7] using 2s complement */
    if (nibble > 7) nibble -= 16;
    return nibble;
}

/*
 * q4_set: pack element at linear index i (value must be in [-7,7])
 */
static inline void q4_set(Q4Tensor *q, size_t i, int val) {
    uint8_t nibble = (uint8_t)(val & 0x0F);
    if (i & 1) {
        q->data[i >> 1] = (q->data[i >> 1] & 0x0F) | (nibble << 4);
    } else {
        q->data[i >> 1] = (q->data[i >> 1] & 0xF0) | nibble;
    }
}

/*
 * q4_conv2d: INT4-weight convolution. Unpack weights to INT8 on-the-fly,
 *            accumulate in INT32. Used for weight-only quantization (W4A8).
 *   inputs are INT8 (8-bit activations), weights are INT4.
 */
void q4_conv2d(const int8_t *input, const Q4Tensor *weights,
               const float *bias, int8_t *output,
               size_t N, size_t C_in, size_t H, size_t W,
               size_t C_out, size_t Kh, size_t Kw,
               int stride, int padding,
               float input_scale, float output_scale);

/*
 * q4_conv2d_fp_act: W4A32 — INT4 weights, float32 activations.
 *   Useful for higher accuracy at the cost of more compute.
 */
void q4_conv2d_fp_act(const float *input, const Q4Tensor *weights,
                      const float *bias, float *output,
                      size_t N, size_t C_in, size_t H, size_t W,
                      size_t C_out, size_t Kh, size_t Kw,
                      int stride, int padding);

/* =========================================================================
 * Mixed Precision: W4A8 scheme (INT4 weights, INT8 activations)
 * This is the recommended scheme for Leon3 at 1W:
 *   - Weights stored as INT4 (2× memory savings vs INT8)
 *   - Activations quantized to INT8 at layer boundaries
 *   - Accumulation in INT32
 *   - Final output requantized to INT8
 * ========================================================================= */
typedef struct {
    int      use_int4_weights;  /* 1=W4A8, 0=W8A8                            */
    int      use_int8_acts;     /* 1=quantize activations, 0=float acts       */
    int      per_channel_w;     /* per-channel weight quantization            */
    float    ptq_percentile;    /* percentile for activation clipping (99.99) */
} MixedPrecisionConfig;

MixedPrecisionConfig mixed_precision_default(void);  /* W4A8, per-channel    */

/* =========================================================================
 * Post-Training Quantization (PTQ) full model pipeline
 * ========================================================================= */

/*
 * ptq_calibrate: run calibration_images through the model, collect stats.
 *   calibration_images: array of N float32 tensors [1,1,H,W]
 *   Returns filled CalibStats.
 */
CalibStats ptq_calibrate(void *model, Tensor *calibration_images, int n,
                         int num_model_layers);

/*
 * ptq_quantize_weights_int8: replace all float32 weight tensors with Q8Tensors.
 * Must be called after ptq_calibrate.
 */
void ptq_quantize_weights_int8(void *model, const CalibStats *stats,
                               int per_channel);

/*
 * ptq_quantize_weights_int4: replace all float32 weight tensors with Q4Tensors.
 * Activations remain INT8. This is W4A8 mixed precision.
 */
void ptq_quantize_weights_int4(void *model, const CalibStats *stats,
                               int per_channel);

/* =========================================================================
 * Quantization-Aware Training (QAT)
 * Simulates quantization noise during training (straight-through estimator).
 * ========================================================================= */

/*
 * qat_fake_quantize_int8: simulate INT8 quantization on a float tensor.
 *   Rounds to nearest INT8-representable value, keeps float32 storage.
 *   Straight-through estimator: grad passes through unchanged.
 */
void qat_fake_quantize_int8(Tensor *t, float scale, int8_t zero_point);

/*
 * qat_fake_quantize_int4: simulate INT4 quantization.
 *   Clamp to [-7,7] grid, then scale back to float32.
 */
void qat_fake_quantize_int4(Tensor *t, float scale);

/* =========================================================================
 * Quantized model save / load
 * Binary format: [magic 'Q8N4'] [precision: 1=int8, 2=int4, 3=mixed]
 *                [num_layers] [for each layer: bits, num_scales, scales[], packed_data[]]
 * ========================================================================= */
int quantized_model_save(const char *path, void *model,
                         const MixedPrecisionConfig *cfg);
int quantized_model_load(const char *path, void *model,
                         MixedPrecisionConfig *cfg_out);

/* =========================================================================
 * Memory footprint estimates
 * ========================================================================= */
size_t estimate_model_size_fp32(size_t num_params);   /* bytes */
size_t estimate_model_size_int8(size_t num_params);   /* bytes */
size_t estimate_model_size_int4(size_t num_params);   /* bytes */
/*
 * YOLOv8n has 3,157,200 parameters:
 *   FP32: 3157200 * 4 = ~12 MB
 *   INT8: 3157200 * 1 = ~3 MB
 *   INT4: 3157200 * 0.5 = ~1.5 MB  ← fits in Leon3 SRAM
 */

#endif /* QUANTIZE_H */
