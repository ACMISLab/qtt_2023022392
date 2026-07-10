/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5283
 * Dataset record id: teacher::codenet_d1d9d15b092b90ee_simple_seed::grounded_direct_v1
 * sample_id: codenet_d1d9d15b092b90ee_simple_seed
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
void minmax(const int *x, int l, int *largest, int *smallest) {
    int max_v = x[0];
    int min_v = x[0];
    for (int i = 1; i < l; ++i) {
        int v = x[i];
        max_v = (v > max_v) ? v : max_v;
        min_v = (v < min_v) ? v : min_v;
    }
    *largest = max_v;
    *smallest = min_v;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void minmax(const int *x, int l, int *largest, int *smallest)
{
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)l);
    size_t vec_len = ((size_t)l / vlmax) * vlmax;

    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)x, vlmax);
    vint32m1_t vmax_v = v0;
    vint32m1_t vmin_v = v0;

    size_t i = vlmax;
    for (; i < vec_len; i += vlmax) {
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vlmax);
        vmax_v = __riscv_vmax_vv_i32m1(vmax_v, vx, vlmax);
        vmin_v = __riscv_vmin_vv_i32m1(vmin_v, vx, vlmax);
    }

    vint32m1_t vmax_s = __riscv_vredmax_vs_i32m1_i32m1(vmax_v, vmax_v, vlmax);
    vint32m1_t vmin_s = __riscv_vredmin_vs_i32m1_i32m1(vmin_v, vmin_v, vlmax);
    int max_v = (int)__riscv_vmv_x_s_i32m1_i32(vmax_s);
    int min_v = (int)__riscv_vmv_x_s_i32m1_i32(vmin_s);

    for (; i < (size_t)l; ++i) {
        int v = x[i];
        max_v = (v > max_v) ? v : max_v;
        min_v = (v < min_v) ? v : min_v;
    }

    *largest = max_v;
    *smallest = min_v;
}
