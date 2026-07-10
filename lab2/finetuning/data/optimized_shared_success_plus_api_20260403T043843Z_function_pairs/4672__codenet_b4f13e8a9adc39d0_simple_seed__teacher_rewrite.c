/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4672
 * Dataset record id: teacher::codenet_b4f13e8a9adc39d0_simple_seed::grounded_direct_v1
 * sample_id: codenet_b4f13e8a9adc39d0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int clear_queue_and_get_value(int *q, int *size) {
    while (*size > 0) {
        (void)q[*size - 1];
        --(*size);
    }
    int value = 1;
    return value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_queue_and_get_value(int *q, int *size)
{
    (void)q;
    int n = *size;
    (void)__riscv_vsetvl_e32m1((size_t)(n > 0 ? n : 0));
    if (n > 0) {
        *size = 0;
    }
    return 1;
}
