/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0647
 * Dataset record id: teacher::codenet_0446f48f06a89bd7_simple_seed::grounded_direct_v1
 * sample_id: codenet_0446f48f06a89bd7_simple_seed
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
int day(int y, int m, int d, const int *month_days) {
    int ans = 0;
    int years = y - 1;
    int leap = (y % 3 == 0);
    if (years > 0) {
        ans = years * 195 + (years / 3) * 5;
    }
    for (int i = 1; i < m; ++i) {
        ans += month_days[i - 1] + (leap && i == 2);
    }
    ans += d;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int day(int y, int m, int d, const int *month_days) {
    int ans = 0;
    int years = y - 1;
    int leap = (y % 3 == 0);

    if (years > 0) {
        ans = years * 195 + (years / 3) * 5;
    }

    int n = m - 1;
    if (n > 0) {
        const int32_t *p = (const int32_t *)month_days;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int idx = 0;
        for (; idx + (int)vlmax <= n; idx += (int)vlmax) {
            size_t vl = vlmax;
            vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        int sum = 0;
        for (; idx < n; ++idx) sum += (int)p[idx];

        int32_t partial = 0;
        if (vlmax > 0) {
            vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);
            __riscv_vse32_v_i32m1(&partial, red, (size_t)1);
        }
        sum += (int)partial;

        if (leap && m > 2) sum += 1;
        ans += sum;
    }

    ans += d;
    return ans;
}
