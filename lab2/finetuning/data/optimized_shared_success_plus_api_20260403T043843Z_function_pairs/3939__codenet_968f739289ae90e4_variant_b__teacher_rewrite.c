/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3939
 * Dataset record id: teacher::codenet_968f739289ae90e4_variant_b::grounded_direct_v1
 * sample_id: codenet_968f739289ae90e4_variant_b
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
int calendar_window_accumulate(const int values[12][31], int month, int day, int radius) {
    const int month_days[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (month < 1 || month > 12) return 0;
    if (day < 1) return 0;
    if (day > month_days[month - 1]) day = month_days[month - 1];
    if (radius < 0) radius = 0;

    long long total = 0;

    for (int mi = 0; mi < month; ++mi) {
        int day_limit = (mi == month - 1) ? day : month_days[mi];
        for (int di = 0; di < day_limit; ++di) {
            int m0 = mi - radius;
            int m1 = mi + radius;
            if (m0 < 0) m0 = 0;
            if (m1 > 11) m1 = 11;

            for (int mj = m0; mj <= m1; ++mj) {
                int d0 = di - radius;
                int d1 = di + radius;
                if (d0 < 0) d0 = 0;
                if (d1 >= month_days[mj]) d1 = month_days[mj] - 1;

                for (int dj = d0; dj <= d1; ++dj) {
                    total += values[mj][dj];
                }
            }
        }
    }

    if (total > 2147483647LL) return 2147483647;
    if (total < -2147483647LL - 1LL) return -2147483647 - 1;
    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calendar_window_accumulate(const int values[12][31], int month, int day, int radius) {
    const int month_days[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (month < 1 || month > 12) return 0;
    if (day < 1) return 0;
    if (day > month_days[month - 1]) day = month_days[month - 1];
    if (radius < 0) radius = 0;

    long long total = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int mi = 0; mi < month; ++mi) {
        int day_limit = (mi == month - 1) ? day : month_days[mi];
        for (int di = 0; di < day_limit; ++di) {
            int m0 = mi - radius;
            int m1 = mi + radius;
            if (m0 < 0) m0 = 0;
            if (m1 > 11) m1 = 11;

            for (int mj = m0; mj <= m1; ++mj) {
                int d0 = di - radius;
                int d1 = di + radius;
                if (d0 < 0) d0 = 0;
                if (d1 >= month_days[mj]) d1 = month_days[mj] - 1;

                size_t len = (size_t)(d1 - d0 + 1);
                const int32_t *base = (const int32_t *)&values[mj][d0];

                size_t idx = 0;
                vint64m2_t vsum = vzero64;
                while (idx + vlmax <= len) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(base + idx, vlmax);
                    vsum = __riscv_vwadd_wv_i64m2(vsum, v, vlmax);
                    idx += vlmax;
                }
                long long tail = 0;
                for (; idx < len; ++idx) tail += base[idx];

                vint64m1_t red =
                    __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
                int64_t lane0 = 0;
                __riscv_vse64_v_i64m1(&lane0, red, 1);
                total += (long long)lane0 + tail;
            }
        }
    }

    if (total > 2147483647LL) return 2147483647;
    if (total < -2147483647LL - 1LL) return -2147483647 - 1;
    return (int)total;
}
