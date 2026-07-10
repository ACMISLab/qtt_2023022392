/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5740
 * Dataset record id: teacher::codenet_ec1ffa91f1dfc475_simple_seed::grounded_direct_v1
 * sample_id: codenet_ec1ffa91f1dfc475_simple_seed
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
int day_of_year_from_month_days(const int *month_days, int month, int day) {
    int total_day = 0;
    for (int i = 0; i < month - 1; ++i) {
        total_day += month_days[i];
    }
    return total_day + day;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int day_of_year_from_month_days(const int *month_days, int month, int day)
{
    int n = month - 1;
    if (n <= 0) {
        return day;
    }

    size_t len = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m8((size_t)-1);

    if (len <= vlmax) {
        size_t vl = __riscv_vsetvl_e32m8(len);
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)month_days, vl);
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t red = __riscv_vredsum_vs_i32m8_i32m1(v, acc, vl);
        int32_t total = __riscv_vmv_x_s_i32m1_i32(red);
        return (int)(total + day);
    }

    vint32m8_t vsum = __riscv_vmv_v_x_i32m8(0, vlmax);
    size_t i = 0;
    for (; i + vlmax <= len; i += vlmax) {
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(month_days + i), vlmax);
        vsum = __riscv_vadd_vv_i32m8(vsum, v, vlmax);
    }

    int32_t tail = 0;
    for (; i < len; ++i) {
        tail += month_days[i];
    }

    vint32m1_t acc = __riscv_vmv_v_x_i32m1(tail, 1);
    vint32m1_t red = __riscv_vredsum_vs_i32m8_i32m1(vsum, acc, vlmax);
    int32_t total = __riscv_vmv_x_s_i32m1_i32(red);
    return (int)(total + day);
}
