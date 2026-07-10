/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4330
 * Dataset record id: teacher::codenet_a5ac9540ecd22564_simple_seed::grounded_direct_v1
 * sample_id: codenet_a5ac9540ecd22564_simple_seed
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
int calc(const int *month_days, int y, int m, int d) {
    int days = month_days[m] - d;
    for (int i = m + 1; i <= 10; ++i) {
        days += month_days[i];
    }
    for (int i = y + 1; i <= 999; ++i) {
        days += 195 + ((i % 3) == 0) * 5;
    }
    return days + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(const int *month_days, int y, int m, int d)
{
    int days = month_days[m] - d;

    if (m < 10) {
        int start = m + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)(11 - start));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(month_days + start), vl);
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, acc, vl);
        days += (int)__riscv_vmv_x_s_i32m1_i32(red);
    }

    if (y < 999) {
        int count_years = 999 - y;
        int div3_count = (999 / 3) - (y / 3);
        days += 195 * count_years + 5 * div3_count;
    }

    return days + 1;
}
