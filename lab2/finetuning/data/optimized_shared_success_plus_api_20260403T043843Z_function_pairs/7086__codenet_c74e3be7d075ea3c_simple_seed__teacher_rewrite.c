/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7086
 * Dataset record id: teacher::codenet_c74e3be7d075ea3c_simple_seed::grounded_direct_v1
 * sample_id: codenet_c74e3be7d075ea3c_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int simple_seed(const int *restrict years, const int days[restrict static 2][11], int y, int m) {
    int ans = 0;

    for (int i = 0; i < y; ++i) {
        ans += years[i];
    }

    const int *restrict month_days = (y % 3 != 0) ? days[0] : days[1];
    for (int i = m + 1; i <= 10; ++i) {
        ans += month_days[i];
    }

    int k = 0;
    return ans + k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict years, const int days[restrict static 2][11], int y, int m)
{
    int32_t ans = 0;

    if (y > 0) {
        const int32_t *p = (const int32_t *)years;
        size_t n = (size_t)y;
        size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - i);
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += vl;
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vsum, 1);
        ans += tmp;
    }

    const int *restrict month_days = (y % 3 != 0) ? days[0] : days[1];
    for (int i = m + 1; i <= 10; ++i) {
        ans += (int32_t)month_days[i];
    }

    int k = 0;
    return (int)(ans + (int32_t)k);
}
