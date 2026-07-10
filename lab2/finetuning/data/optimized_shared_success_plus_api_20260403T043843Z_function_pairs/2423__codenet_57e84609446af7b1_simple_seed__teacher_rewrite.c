/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2423
 * Dataset record id: teacher::codenet_57e84609446af7b1_simple_seed::grounded_direct_v1
 * sample_id: codenet_57e84609446af7b1_simple_seed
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
int sum_day_counts(const int *day, int y) {
    int count = 0;
    for (int i = 1; i < y; ++i) {
        const int *row = day + i * 11;
        for (int j = 1; j <= 10; ++j) {
            count += row[j];
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_day_counts(const int *day, int y)
{
    const int32_t *day32 = (const int32_t *)day;
    int count = 0;

    size_t vl0 = __riscv_vsetvl_e32m1(10);
    int off1 = (int)vl0;
    int rem = 10 - off1;
    size_t vl1 = (rem > 0) ? __riscv_vsetvl_e32m1((size_t)rem) : 0;
    int off2 = off1 + (int)vl1;
    rem -= (int)vl1;
    size_t vl2 = (rem > 0) ? __riscv_vsetvl_e32m1((size_t)rem) : 0;

    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl0);
    vint32m1_t acc1;
    vint32m1_t acc2;
    if (vl1) {
        acc1 = __riscv_vmv_v_x_i32m1(0, vl1);
    }
    if (vl2) {
        acc2 = __riscv_vmv_v_x_i32m1(0, vl2);
    }

    for (int i = 1; i < y; ++i) {
        const int32_t *row = day32 + (ptrdiff_t)i * 11 + 1;

        acc0 = __riscv_vadd_vv_i32m1(acc0, __riscv_vle32_v_i32m1(row, vl0), vl0);
        if (vl1) {
            acc1 = __riscv_vadd_vv_i32m1(acc1, __riscv_vle32_v_i32m1(row + off1, vl1), vl1);
        }
        if (vl2) {
            acc2 = __riscv_vadd_vv_i32m1(acc2, __riscv_vle32_v_i32m1(row + off2, vl2), vl2);
        }
    }

    vint32m1_t z0 = __riscv_vmv_v_x_i32m1(0, vl0);
    count += __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc0, z0, vl0));
    if (vl1) {
        vint32m1_t z1 = __riscv_vmv_v_x_i32m1(0, vl1);
        count += __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc1, z1, vl1));
    }
    if (vl2) {
        vint32m1_t z2 = __riscv_vmv_v_x_i32m1(0, vl2);
        count += __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(acc2, z2, vl2));
    }

    return count;
}
