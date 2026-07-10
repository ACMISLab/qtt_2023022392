/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5124
 * Dataset record id: teacher::codenet_c9326bfa720f5df6_variant_b::grounded_direct_v1
 * sample_id: codenet_c9326bfa720f5df6_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
long long weighted_calendar_neighborhood_sum(const int days_per_month[12], const int values[12][31], int month, int day, int radius)
{
    if (month < 0) month = 0;
    if (month > 11) month = 11;
    if (radius < 0) radius = 0;

    int month_days = days_per_month[month];
    if (month_days < 1) month_days = 1;
    if (month_days > 31) month_days = 31;
    if (day < 1) day = 1;
    if (day > month_days) day = month_days;

    int target_index = day - 1;
    for (int i = 0; i < month; ++i) {
        int len = days_per_month[i];
        if (len < 0) len = 0;
        if (len > 31) len = 31;
        target_index += len;
    }

    long long total = 0;
    int linear_index = 0;
    for (int m = 0; m < 12; ++m) {
        int len = days_per_month[m];
        if (len < 0) len = 0;
        if (len > 31) len = 31;
        for (int d = 0; d < len; ++d) {
            int dist = linear_index - target_index;
            if (dist < 0) dist = -dist;
            if (dist <= radius) {
                int weight = radius - dist + 1;
                total += (long long)values[m][d] * (long long)weight;
            }
            ++linear_index;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long weighted_calendar_neighborhood_sum(const int days_per_month[12], const int values[12][31], int month, int day, int radius)
{
    if (month < 0) month = 0;
    if (month > 11) month = 11;
    if (radius < 0) radius = 0;

    int month_days = days_per_month[month];
    if (month_days < 1) month_days = 1;
    if (month_days > 31) month_days = 31;
    if (day < 1) day = 1;
    if (day > month_days) day = month_days;

    int clamped_days[12];
    int target_index = day - 1;
    int total_days = 0;
    for (int i = 0; i < 12; ++i) {
        int len = days_per_month[i];
        if (len < 0) len = 0;
        if (len > 31) len = 31;
        clamped_days[i] = len;
        if (i < month) target_index += len;
        total_days += len;
    }

    if (total_days <= 0) return 0;

    long long left64 = (long long)target_index - (long long)radius;
    long long right64 = (long long)target_index + (long long)radius;
    int left = left64 > 0 ? (int)left64 : 0;
    int right = right64 < (long long)(total_days - 1) ? (int)right64 : (total_days - 1);
    if (left > right) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1(31);
    if (vlmax == 0) return 0;

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    const int32_t idx_offsets[31] = {
        0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    };

    int linear_index = 0;
    for (int m = 0; m < 12; ++m) {
        int len = clamped_days[m];
        int month_start = linear_index;
        int month_end = month_start + len - 1;

        if (len > 0 && !(month_end < left || month_start > right)) {
            int local_start = 0;
            if (left > month_start) local_start = left - month_start;
            int local_end = len - 1;
            if (right < month_end) local_end = right - month_start;

            int pos = local_start;
            while (pos <= local_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(local_end - pos + 1));

                vint32m1_t vvals =
                    __riscv_vle32_v_i32m1((const int32_t *)&values[m][pos], vl);
                vint32m1_t voffs = __riscv_vle32_v_i32m1(idx_offsets, vl);

                int32_t base = (int32_t)(month_start + pos);
                vint32m1_t vidx = __riscv_vadd_vx_i32m1(voffs, base, vl);
                vint32m1_t vtgt =
                    __riscv_vmv_v_x_i32m1((int32_t)target_index, vl);
                vint32m1_t vmax = __riscv_vmax_vv_i32m1(vidx, vtgt, vl);
                vint32m1_t vmin = __riscv_vmin_vv_i32m1(vidx, vtgt, vl);
                vint32m1_t vdist = __riscv_vsub_vv_i32m1(vmax, vmin, vl);

                vint32m1_t vrp1 = __riscv_vmv_v_x_i32m1((int32_t)(radius + 1), vl);
                vint32m1_t vweight = __riscv_vsub_vv_i32m1(vrp1, vdist, vl);

                vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vvals, vweight, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                pos += (int)vl;
            }
        }

        linear_index += len;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vreduced = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t out[1];
    __riscv_vse64_v_i64m1(out, vreduced, 1);
    return (long long)out[0];
}
