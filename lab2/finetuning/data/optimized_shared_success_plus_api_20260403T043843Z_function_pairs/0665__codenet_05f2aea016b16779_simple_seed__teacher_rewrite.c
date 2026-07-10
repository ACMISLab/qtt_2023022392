/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0665
 * Dataset record id: teacher::codenet_05f2aea016b16779_simple_seed::grounded_direct_v1
 * sample_id: codenet_05f2aea016b16779_simple_seed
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
int days_until_1000(int year, int month, const int *days_of_month_table, const int *days_of_year_table) {
    int result = 0;
    int month_base = year * 12;
    for (int m = month + 1; m <= 10; ++m) {
        result += days_of_month_table[month_base + m];
    }
    for (int y = year + 1; y <= 999; ++y) {
        result += days_of_year_table[y];
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int days_until_1000(int year, int month, const int *days_of_month_table, const int *days_of_year_table)
{
    int result = 0;
    int month_base = year * 12;

    for (int m = month + 1; m <= 10; ++m) {
        result += days_of_month_table[month_base + m];
    }

    if (year < 999) {
        int start_y = year + 1;
        size_t n = (size_t)(999 - year);
        const int32_t *p = (const int32_t *)(days_of_year_table + start_y);

        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t i = 0;
        for (; i + vlmax <= n; i += vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        int year_sum = 0;
        if (i < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - i);
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
            vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, acc0, vl);
            int32_t tmp;
            __riscv_vse32_v_i32m1(&tmp, red, 1);
            year_sum += (int)tmp;
        }

        {
            vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);
            int32_t tmp;
            __riscv_vse32_v_i32m1(&tmp, red, 1);
            year_sum += (int)tmp;
        }

        result += year_sum;
    }

    return result;
}
