/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5519
 * Dataset record id: teacher::codenet_db370878834fbf92_simple_seed::grounded_direct_v1
 * sample_id: codenet_db370878834fbf92_simple_seed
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
int trimmed_mean_excluding_min_max(const int *restrict a, int n) {
    int sum = 0;
    int min_v = a[0];
    int max_v = a[0];

    for (int i = 0; i < n; ++i) {
        int v = a[i];
        sum += v;
        min_v = (v < min_v) ? v : min_v;
        max_v = (v > max_v) ? v : max_v;
    }

    return (sum - min_v - max_v) / (n - 2);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trimmed_mean_excluding_min_max(const int *restrict a, int n)
{
    int sum = 0;
    int min_v = a[0];
    int max_v = a[0];

    size_t n_u = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    size_t vec_n = n_u - (n_u % vlmax);

    if (vec_n != 0) {
        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)a, vlmax);
        vint32m1_t vsum = v0;
        vint32m1_t vmin = v0;
        vint32m1_t vmax = v0;

        for (size_t i = vlmax; i < vec_n; i += vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
            vmin = __riscv_vmin_vv_i32m1(vmin, v, vlmax);
            vmax = __riscv_vmax_vv_i32m1(vmax, v, vlmax);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred_sum = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        int32_t sum_vec = 0;
        __riscv_vse32_v_i32m1(&sum_vec, vred_sum, 1);
        sum = (int)sum_vec;

        vint32m1_t vinit_min = __riscv_vmv_v_x_i32m1(min_v, vlmax);
        vint32m1_t vred_min = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit_min, vlmax);
        int32_t min_vec = 0;
        __riscv_vse32_v_i32m1(&min_vec, vred_min, 1);
        min_v = (int)min_vec;

        vint32m1_t vinit_max = __riscv_vmv_v_x_i32m1(max_v, vlmax);
        vint32m1_t vred_max = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit_max, vlmax);
        int32_t max_vec = 0;
        __riscv_vse32_v_i32m1(&max_vec, vred_max, 1);
        max_v = (int)max_vec;
    }

    for (size_t i = vec_n; i < n_u; ++i) {
        int v = a[i];
        sum += v;
        min_v = (v < min_v) ? v : min_v;
        max_v = (v > max_v) ? v : max_v;
    }

    return (sum - min_v - max_v) / (n - 2);
}
