/* accelerator.c — thin pure-C accelerator shim for INT8/INT4 paths
 * This file exposes small helpers to apply PTQ calibration/quantization
 * and to call the low-level quantized convolution kernels.
 */

#include "accelerator.h"
#include "quantize.h"
#include <stdio.h>

MixedPrecisionConfig accel_default_config(void) {
    return mixed_precision_default();
}

int accel_calibrate_model(void *model, Tensor *calib_images, int n_images, int num_layers, CalibStats *out_stats) {
    if (!out_stats) return -1;
    CalibStats stats = ptq_calibrate(model, calib_images, n_images, num_layers);
    if (stats.num_layers <= 0) return -1;
    *out_stats = stats;
    return 0;
}

int accel_apply_ptq_int8(void *model, const CalibStats *stats, int per_channel) {
    if (!stats || !model) return -1;
    ptq_quantize_weights_int8(model, stats, per_channel);
    return 0;
}

int accel_apply_ptq_int4(void *model, const CalibStats *stats, int per_channel) {
    if (!stats || !model) return -1;
    ptq_quantize_weights_int4(model, stats, per_channel);
    return 0;
}

void accel_q8_conv2d(const int8_t *input_int8, const Q8Tensor *weights,
                     const float *bias, int8_t *output_int8,
                     size_t N, size_t C_in, size_t H, size_t W,
                     size_t C_out, size_t Kh, size_t Kw,
                     int stride, int padding,
                     float input_scale, float output_scale) {
    /* Thin forwarding wrapper — callers must ensure input is already quantized
     * and that scales are provided for proper requantization.
     */
    q8_conv2d(input_int8, weights, bias, output_int8,
              N, C_in, H, W, C_out, Kh, Kw, stride, padding,
              input_scale, output_scale);
}

void accel_q4_conv2d(const int8_t *input_int8, const Q4Tensor *weights,
                     const float *bias, int8_t *output_int8,
                     size_t N, size_t C_in, size_t H, size_t W,
                     size_t C_out, size_t Kh, size_t Kw,
                     int stride, int padding,
                     float input_scale, float output_scale) {
    q4_conv2d(input_int8, weights, bias, output_int8,
              N, C_in, H, W, C_out, Kh, Kw, stride, padding,
              input_scale, output_scale);
}
