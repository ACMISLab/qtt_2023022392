/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2108
 * Dataset record id: teacher::codenet_4be817502c11f502_simple_seed::grounded_direct_v1
 * sample_id: codenet_4be817502c11f502_simple_seed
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
int days_until_date(const int *month_days, int y, int z) {
    int res = 0;
    for (int i = 1; i < y; ++i) {
        res += month_days[i - 1];
    }
    res += z - 1;
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int days_until_date(const int *month_days, int y, int z)
{
    int res = 0;
    int n = y - 1;
    if (n > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        size_t i = 0;
        size_t step = vl;
        for (; i + step <= (size_t)n; i += step) {
            vint32m1_t v =
                __riscv_vle32_v_i32m1((const int32_t *)(month_days + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        int tail_sum = 0;
        for (; i < (size_t)n; ++i) {
            tail_sum += month_days[i];
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        int32_t tmp;
        __riscv_vse32_v_i32m1(&tmp, vsum, vl1);
        res = (int)tmp + tail_sum;
    }

    res += z - 1;
    return res;
}
