/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3198
 * Dataset record id: teacher::codenet_794df5a4f2e49680_simple_seed::grounded_direct_v1
 * sample_id: codenet_794df5a4f2e49680_simple_seed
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
int sum_days_until_1000(const int *month_days, int y, int m, int d) {
    int sum = 1;
    sum += month_days[m - 1] - d;
    m++;
    while (y < 1000) {
        int wrap = m > 10;
        m -= wrap * 10;
        y += wrap;
        sum += month_days[m - 1] * (y < 1000);
        m++;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_days_until_1000(const int *month_days, int y, int m, int d)
{
    int sum = 1;
    sum += month_days[m - 1] - d;
    m++;

    if (y >= 1000) {
        return sum;
    }

    if (m > 10) {
        m -= 10;
        y += 1;
        if (y >= 1000) {
            return sum;
        }
    }

    const int32_t *md = (const int32_t *)month_days;

    size_t vlmax = __riscv_vsetvl_e32m1(10);
    vint32m1_t vacc_year = __riscv_vmv_v_x_i32m1(0, vlmax);
    int32_t year_tail = 0;
    int yi = 0;
    for (; yi + (int)vlmax <= 10; yi += (int)vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(md + yi, vlmax);
        vacc_year = __riscv_vadd_vv_i32m1(vacc_year, v, vlmax);
    }
    for (; yi < 10; ++yi) {
        year_tail += md[yi];
    }
    vint32m1_t vz_year = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vyr = __riscv_vredsum_vs_i32m1_i32m1(vacc_year, vz_year, vlmax);
    int32_t year_sum = __riscv_vmv_x_s_i32m1_i32(vyr) + year_tail;

    int first_len = 10 - m + 1;
    int32_t first_sum = 0;
    if (first_len > 0) {
        const int32_t *md_off = md + (m - 1);
        size_t fvlmax = __riscv_vsetvl_e32m1((size_t)first_len);
        vint32m1_t vacc_first = __riscv_vmv_v_x_i32m1(0, fvlmax);
        int32_t first_tail = 0;
        int fi = 0;
        for (; fi + (int)fvlmax <= first_len; fi += (int)fvlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(md_off + fi, fvlmax);
            vacc_first = __riscv_vadd_vv_i32m1(vacc_first, v, fvlmax);
        }
        for (; fi < first_len; ++fi) {
            first_tail += md_off[fi];
        }
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, fvlmax);
        vint32m1_t vr = __riscv_vredsum_vs_i32m1_i32m1(vacc_first, vz, fvlmax);
        first_sum = __riscv_vmv_x_s_i32m1_i32(vr) + first_tail;
    }

    long long years_to_process = 1000LL - (long long)y;
    long long total = (long long)sum + (long long)first_sum;
    if (years_to_process > 1) {
        total += (long long)year_sum * (years_to_process - 1);
    }
    return (int)total;
}
