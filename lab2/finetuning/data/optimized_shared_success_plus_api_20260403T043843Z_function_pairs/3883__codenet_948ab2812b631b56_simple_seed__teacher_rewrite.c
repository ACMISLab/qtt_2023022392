/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3883
 * Dataset record id: teacher::codenet_948ab2812b631b56_simple_seed::grounded_direct_v1
 * sample_id: codenet_948ab2812b631b56_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void add_bias_inplace(int *arr, int n, int bias) {
    int i = 0;
    while (i < n) {
        arr[i] = arr[i] + bias;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void add_bias_inplace(int *arr, int n, int bias)
{
    if (n <= 0) {
        return;
    }

    const int32_t bb = (int32_t)bias;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        v = __riscv_vadd_vx_i32m1(v, bb, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), v, vl);
        i += (int)vl;
    }
}
