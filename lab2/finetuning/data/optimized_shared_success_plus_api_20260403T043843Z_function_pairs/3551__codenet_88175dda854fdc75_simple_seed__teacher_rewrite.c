/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3551
 * Dataset record id: teacher::codenet_88175dda854fdc75_simple_seed::grounded_direct_v1
 * sample_id: codenet_88175dda854fdc75_simple_seed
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
int days(int y, int m, int d, const int *month_days) {
    int sum = d;
    for (int i = 1; i < y; ++i) {
        sum += 195 + (((i % 3) == 0) * 5);
    }
    for (int i = 1; i < m; ++i) {
        int keep = ((y % 3) == 0) || ((i % 2) == 1);
        sum += month_days[i - 1] - (keep ? 0 : 1);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int days(int y, int m, int d, const int *month_days)
{
    int sum = d;

    int years = y - 1;
    if (years > 0) {
        sum += years * 195;
        sum += (years / 3) * 5;
    }

    int n = m - 1;
    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vmd = __riscv_vle32_v_i32m1((const int32_t *)(month_days + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmd, vl);
            i += (int)vl;
        }
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vlmax);
        int32_t vec_sum;
        __riscv_vse32_v_i32m1(&vec_sum, red, (size_t)1);
        sum += (int)vec_sum;

        if ((y % 3) != 0) {
            sum -= (n / 2);
        }
    }

    return sum;
}
