/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1259
 * Dataset record id: teacher::codenet_2cb80cad61e8f38b_simple_seed::grounded_direct_v1
 * sample_id: codenet_2cb80cad61e8f38b_simple_seed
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
int computeDays(int y, int m, int d, const int *month_days){
    int years = y - 1;
    int leap_years = years / 3;
    int days = leap_years * 200 + (years - leap_years) * 195 + d;
    for (int i = 0; i < m - 1; ++i) {
        days += month_days[i];
    }
    return days;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int computeDays(int y, int m, int d, const int *month_days)
{
    int years = y - 1;
    int leap_years = years / 3;
    int days = leap_years * 200 + (years - leap_years) * 195 + d;

    int n = m - 1;
    if (n > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        vint32m1_t vacc = vzero;

        for (int i = 0; i < n; i += (int)vlmax) {
            const int rem = n - i;
            const int32_t *p = (const int32_t *)(month_days + i);

            if (rem >= (int)vlmax) {
                const vint32m1_t v = __riscv_vle32_v_i32m1(p, vlmax);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            } else {
                const vbool32_t m0 = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                const vint32m1_t v = __riscv_vle32_v_i32m1_m(m0, p, vlmax);
                vacc = __riscv_vadd_vv_i32m1_m(m0, vacc, v, vlmax);
            }
        }

        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t sum = 0;
        const size_t vl1 = __riscv_vsetvl_e32m1(1);
        __riscv_vse32_v_i32m1(&sum, vred, vl1);
        days += (int)sum;
    }

    return days;
}
