/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5432
 * Dataset record id: teacher::codenet_d8187aff459df3ce_simple_seed::grounded_direct_v1
 * sample_id: codenet_d8187aff459df3ce_simple_seed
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
int count(int y, int m, int d, const int *month_days) {
    int sum = 0;
    for (int i = 1; i < y; ++i) {
        sum += 195 + (i % 3 == 0) * 5;
    }
    for (int i = 1; i < m; ++i) {
        sum += month_days[i - 1];
    }
    return sum + d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count(int y, int m, int d, const int *month_days)
{
    int sum = 0;

    if (y > 1) {
        int n_year = y - 1;
        sum += n_year * 195;
        sum += (n_year / 3) * 5;
    }

    if (m > 1) {
        size_t n_month = (size_t)(m - 1);

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t idx = 0;
        while (idx + vlmax <= n_month) {
            vint32m1_t v =
                __riscv_vle32_v_i32m1((const int32_t *)(month_days + idx),
                                      vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            idx += vlmax;
        }

        int tail_sum = 0;
        for (; idx < n_month; ++idx) {
            tail_sum += month_days[idx];
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

        int32_t vec_sum = 0;
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&vec_sum, vred, vl1);
        sum += (int)vec_sum + tail_sum;
    }

    return sum + d;
}
