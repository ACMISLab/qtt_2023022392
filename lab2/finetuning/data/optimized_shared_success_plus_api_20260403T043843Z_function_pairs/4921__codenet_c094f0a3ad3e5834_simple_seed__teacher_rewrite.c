/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4921
 * Dataset record id: teacher::codenet_c094f0a3ad3e5834_simple_seed::grounded_direct_v1
 * sample_id: codenet_c094f0a3ad3e5834_simple_seed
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
int days(int y, int m, int d, const int *month_days){
    int s = (y - 1) * 195 + ((y - 1) / 3) * 5;
    for(int i = 1; i < m; ++i){
        s += *(month_days + i - 1);
    }
    s += d;
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int days(int y, int m, int d, const int *month_days)
{
    int t = y - 1;
    int s = t * 195 + (t / 3) * 5;

    int n = m - 1;
    if (n > 0) {
        size_t nn = (size_t)n;
        size_t vlmax = __riscv_vsetvl_e32m1(nn);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t i = 0;
        for (; i + vlmax <= nn; i += vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(month_days + i), vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);

        int32_t month_sum = 0;
        __riscv_vse32_v_i32m1(&month_sum, red, 1);

        for (; i < nn; ++i) {
            month_sum += month_days[i];
        }

        s += (int)month_sum;
    }

    s += d;
    return s;
}
