/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5895
 * Dataset record id: teacher::codenet_f992874de698aafb_simple_seed::grounded_direct_v1
 * sample_id: codenet_f992874de698aafb_simple_seed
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
int trimmed_mean_excluding_min_max(const int *restrict data, int dataLength) {
    if (dataLength <= 2) return 0;
    int total = 0;
    int max = data[0];
    int min = data[0];

    for (int i = 0; i < dataLength; ++i) {
        int v = data[i];
        total += v;
        max = (v > max) ? v : max;
        min = (v < min) ? v : min;
    }

    total -= (max + min);
    return total / (dataLength - 2);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trimmed_mean_excluding_min_max(const int *restrict data, int dataLength)
{
    if (dataLength <= 2) return 0;

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)dataLength);
    size_t vl = vlmax;

    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)data, vl);
    vint32m1_t vsum = v0;
    vint32m1_t vmax = v0;
    vint32m1_t vmin = v0;
    i += (int)vl;

    while (i < dataLength) {
        vl = __riscv_vsetvl_e32m1((size_t)(dataLength - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(data + i), vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, v, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    int total = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax));
    int max = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(vmax, vmax, vlmax));
    int min = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmin_vs_i32m1_i32m1(vmin, vmin, vlmax));

    total -= (max + min);
    return total / (dataLength - 2);
}
