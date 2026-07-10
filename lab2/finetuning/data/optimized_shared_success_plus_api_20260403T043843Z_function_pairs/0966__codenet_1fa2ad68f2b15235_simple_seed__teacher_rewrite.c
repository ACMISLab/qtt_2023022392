/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0966
 * Dataset record id: teacher::codenet_1fa2ad68f2b15235_simple_seed::grounded_direct_v1
 * sample_id: codenet_1fa2ad68f2b15235_simple_seed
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
int calc_days_simple(int y, int m, int d, const int *month_days) {
    int days = 0;
    int leap = (y % 3 == 0);
    for (int nowm = 1; nowm < m; ++nowm) {
        days += month_days[nowm - 1] + leap;
    }
    return days + d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc_days_simple(int y, int m, int d, const int *month_days)
{
    int leap = (y % 3 == 0);
    int n = m - 1;
    int32_t sum = 0;

    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(month_days + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t out;
        __riscv_vse32_v_i32m1(&out, red, 1);
        sum = out;
    }

    sum += (int32_t)leap * (int32_t)n;
    return (int)sum + d;
}
