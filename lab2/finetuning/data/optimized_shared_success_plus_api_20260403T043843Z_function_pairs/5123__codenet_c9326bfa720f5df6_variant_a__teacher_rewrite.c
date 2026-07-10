/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5123
 * Dataset record id: teacher::codenet_c9326bfa720f5df6_variant_a::grounded_direct_v1
 * sample_id: codenet_c9326bfa720f5df6_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int compute_adjusted_ordinal_day(const int *days_per_month,
                                 int month_index,
                                 int day_in_month,
                                 const int *special_days,
                                 int special_count,
                                 int step) {
    if (step <= 0) {
        step = 1;
    }

    int ordinal = day_in_month;
    for (int i = 0; i < month_index; ++i) {
        ordinal += days_per_month[i];
    }

    for (int i = 0; i < special_count; i += step) {
        int s = special_days[i];
        if (s >= 0 && s < ordinal) {
            ordinal += 1;
        } else if (s == ordinal) {
            ordinal += 2;
        }
    }

    return ordinal;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_adjusted_ordinal_day(const int *days_per_month, int month_index, int day_in_month, const int *special_days, int special_count, int step)
{
    if (step <= 0) {
        step = 1;
    }

    int ordinal = day_in_month;

    if (month_index > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        const int *ptr = days_per_month;
        int remaining = month_index;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(ptr, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            ptr += vl;
            remaining -= (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        int sum_months = 0;
        __riscv_vse32_v_i32m1(&sum_months, red, 1);
        ordinal += sum_months;
    }

    for (int i = 0; i < special_count; i += step) {
        int s = special_days[i];
        if (s >= 0 && s < ordinal) {
            ordinal += 1;
        } else if (s == ordinal) {
            ordinal += 2;
        }
    }

    return ordinal;
}
