/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0892
 * Dataset record id: teacher::codenet_18baa24f9469c03b_simple_seed::grounded_direct_v1
 * sample_id: codenet_18baa24f9469c03b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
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
void add_bias(float *arr, int n, float bias) {
    int i = 0;
    while (i < n) {
        arr[i] = arr[i] + bias;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void add_bias(float *arr, int n, float bias)
{
    if (n <= 0) {
        return;
    }

    float *p = arr;
    size_t remaining = (size_t)n;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vfloat32m1_t v = __riscv_vle32_v_f32m1(p, vl);
        v = __riscv_vfadd_vf_f32m1(v, bias, vl);
        __riscv_vse32_v_f32m1(p, v, vl);
        p += vl;
        remaining -= vl;
    }
}
