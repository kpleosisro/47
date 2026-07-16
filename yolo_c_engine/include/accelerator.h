#ifndef ACCELERATOR_H
#define ACCELERATOR_H

/* accelerator.h — pure-C int8/int4 helper shim for edge/FPGA detection
 * Provides convenience wrappers around existing quantize APIs and
 * conv entry points to make integrating a W4A8/W8A8 inference path easier.
 */

#include "quantize.h"
#include "tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize accelerator config from mixed-precision defaults */
MixedPrecisionConfig accel_default_config(void);

/* Calibration helpers — run per-layer activation calibration */
int accel_calibrate_model(void *model, Tensor *calib_images, int n_images, int num_layers, CalibStats *out_stats);

/* Apply PTQ to model weights: int8 or int4 (W8A8 or W4A8) */
int accel_apply_ptq_int8(void *model, const CalibStats *stats, int per_channel);
int accel_apply_ptq_int4(void *model, const CalibStats *stats, int per_channel);

/* Lightweight wrappers for conv entry points — these call into q8/q4 conv kernels
 * The wrappers are intentionally thin so the caller (model code) can decide
 * how to quantize activations and manage scales/zero-points.
 */
void accel_q8_conv2d(const int8_t *input_int8, const Q8Tensor *weights,
                     const float *bias, int8_t *output_int8,
                     size_t N, size_t C_in, size_t H, size_t W,
                     size_t C_out, size_t Kh, size_t Kw,
                     int stride, int padding,
                     float input_scale, float output_scale);

void accel_q4_conv2d(const int8_t *input_int8, const Q4Tensor *weights,
                     const float *bias, int8_t *output_int8,
                     size_t N, size_t C_in, size_t H, size_t W,
                     size_t C_out, size_t Kh, size_t Kw,
                     int stride, int padding,
                     float input_scale, float output_scale);

#ifdef __cplusplus
}
#endif

#endif /* ACCELERATOR_H */
