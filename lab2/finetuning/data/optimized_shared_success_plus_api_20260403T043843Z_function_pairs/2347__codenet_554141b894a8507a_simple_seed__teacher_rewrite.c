/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2347
 * Dataset record id: teacher::codenet_554141b894a8507a_simple_seed::grounded_direct_v1
 * sample_id: codenet_554141b894a8507a_simple_seed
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
int accumulate_days_before_month(const int *day_row, int m, int d, int count) {
    for (int i = 1; i < m; ++i) {
        count += day_row[i];
    }
    count += d;
    count -= 1;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_days_before_month(const int *day_row, int m, int d, int count)
{
    if (m > 1) {
        const int *ptr = day_row + 1;
        size_t remaining = (size_t)(m - 1);

        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v32 = __riscv_vle32_v_i32m1((const int32_t *)ptr, vl);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
            ptr += vl;
            remaining -= vl;
        }

        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vlmax);
        int64_t sum = 0;
        __riscv_vse64_v_i64m1(&sum, red, 1);
        count += (int)sum;
    }

    count += d;
    count -= 1;
    return count;
}
