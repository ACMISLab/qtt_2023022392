/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1010
 * Dataset record id: teacher::codenet_23807fa029bd1033_simple_seed::grounded_direct_v1
 * sample_id: codenet_23807fa029bd1033_simple_seed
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
int accumulate_remove_fall(int h, const int *restrict remove_vals, const int *restrict fall_vals, int *restrict fg_out) {
    int res = 0;
    int fg = 0;
    int total = h * 5;
    for (int idx = 0; idx < total; ++idx) {
        res += remove_vals[idx];
        fg |= (fall_vals[idx] != 0);
    }
    *fg_out = fg;
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_remove_fall(int h, const int *restrict remove_vals, const int *restrict fall_vals, int *restrict fg_out)
{
    int res = 0;
    int fg = 0;
    int total = h * 5;

    if (total <= 0) {
        *fg_out = 0;
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m8((size_t)total);
    vint32m8_t vsum = __riscv_vmv_v_x_i32m8(0, vl);
    vint32m8_t vorig = __riscv_vmv_v_x_i32m8(0, vl);

    size_t idx = 0;
    size_t vec_end = ((size_t)total / vl) * vl;
    for (; idx < vec_end; idx += vl) {
        vint32m8_t vremove = __riscv_vle32_v_i32m8((const int32_t *)(remove_vals + idx), vl);
        vsum = __riscv_vadd_vv_i32m8(vsum, vremove, vl);

        vint32m8_t vfall = __riscv_vle32_v_i32m8((const int32_t *)(fall_vals + idx), vl);
        vorig = __riscv_vor_vv_i32m8(vorig, vfall, vl);
    }

    for (; idx < (size_t)total; ++idx) {
        res += remove_vals[idx];
        fg |= (fall_vals[idx] != 0);
    }

    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl1);

    vint32m1_t vred_sum = __riscv_vredsum_vs_i32m8_i32m1(vsum, vzero, vl);
    int32_t sum_val;
    __riscv_vse32_v_i32m1(&sum_val, vred_sum, vl1);
    res += (int)sum_val;

    vint32m1_t vred_or = __riscv_vredor_vs_i32m8_i32m1(vorig, vzero, vl);
    int32_t or_val;
    __riscv_vse32_v_i32m1(&or_val, vred_or, vl1);
    fg |= (or_val != 0);

    *fg_out = fg;
    return res;
}
