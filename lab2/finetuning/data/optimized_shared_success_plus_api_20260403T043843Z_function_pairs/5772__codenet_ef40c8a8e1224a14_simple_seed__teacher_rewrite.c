/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5772
 * Dataset record id: teacher::codenet_ef40c8a8e1224a14_simple_seed::grounded_direct_v1
 * sample_id: codenet_ef40c8a8e1224a14_simple_seed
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
int count_all_cols(const int *col_counts, int C) {
    int count = 0;
    for (int p = 0; p < C; p++) {
        count += col_counts[p];
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_all_cols(const int *col_counts, int C)
{
    if (C <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= C; i += (int)vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(col_counts + i), vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    vint32m1_t vred =
        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int count = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < C; ++i) {
        count += col_counts[i];
    }

    return count;
}
