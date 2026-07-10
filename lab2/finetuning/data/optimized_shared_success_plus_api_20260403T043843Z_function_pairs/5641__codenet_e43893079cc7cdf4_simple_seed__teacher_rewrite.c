/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5641
 * Dataset record id: teacher::codenet_e43893079cc7cdf4_simple_seed::grounded_direct_v1
 * sample_id: codenet_e43893079cc7cdf4_simple_seed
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
int count_days_to_1000(int year, int month, int day, const int *month_days) {
    int days = 0;
    int leap = (year % 3 == 0);
    for (int indexYear = year + 1; indexYear < 1000; ++indexYear) {
        days += (indexYear % 3 == 0) ? 200 : 195;
    }
    for (int indexMonth = month + 1; indexMonth <= 10; ++indexMonth) {
        int base = month_days[indexMonth];
        days += base + leap * (20 - base);
    }
    days += (!leap && month % 2 == 0) ? (20 - day) : (21 - day);
    return days;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_days_to_1000(int year, int month, int day, const int *month_days)
{
    int days = 0;
    int leap = (year % 3 == 0);

    {
        int64_t start = (int64_t)year + 1;
        int64_t end = 999;
        if (start <= end) {
            int64_t total = end - start + 1;

            int64_t s1 = start - 1;
            int64_t floor_s1 = (s1 >= 0) ? (s1 / 3) : -(((-s1) + 2) / 3);
            int64_t floor_end = end / 3;

            int64_t div3 = floor_end - floor_s1;
            int64_t non3 = total - div3;

            days += (int)(div3 * 200 + non3 * 195);
        }
    }

    {
        int startMonth = month + 1;
        if (startMonth <= 10) {
            size_t count = (size_t)(10 - startMonth + 1);
            size_t vlmax = __riscv_vsetvl_e32m1(count);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            if (leap) {
                for (size_t i = 0; i < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1(count - i);
                    vint32m1_t v20 = __riscv_vmv_v_x_i32m1(20, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v20, vl);
                    i += vl;
                }
            } else {
                const int32_t *ptr = (const int32_t *)(month_days + startMonth);
                for (size_t i = 0; i < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1(count - i);
                    vint32m1_t vbase = __riscv_vle32_v_i32m1(ptr + i, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vbase, vl);
                    i += vl;
                }
            }

            __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            days += (int)__riscv_vmv_x_s_i32m1_i32(vsum);
        }
    }

    days += (!leap && (month % 2 == 0)) ? (20 - day) : (21 - day);
    return days;
}
