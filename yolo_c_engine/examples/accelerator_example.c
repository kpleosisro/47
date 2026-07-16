/* accelerator_example.c — demonstrates PTQ + inference flow with accelerator shim
 * Build: from yolo_c_engine root run `gcc -Iinclude -I../include -o accel_example examples/accelerator_example.c src/quantize.c src/accelerator.c src/tensor.c`
 * This example is illustrative: it assumes you have a model object and tensors
 * prepared; it shows the calibration → quantize → inference sequence.
 */

#include "accelerator.h"
#include "quantize.h"
#include "tensor.h"
#include <stdio.h>

int main(void) {
    /* Pseudocode: user must provide `model` and `calib_images` tensors. */
    void *model = NULL; /* load or construct model */
    (void)model;

    printf("accelerator_example: This example demonstrates using the accel API.\n");
    printf("Implement model load + input preparation, then call accel_calibrate_model and accel_apply_ptq_* to quantize.\n");

    return 0;
}
