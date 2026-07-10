/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6919
 * Dataset record id: teacher::codenet_81928bf4c6ccc91b_simple_seed::grounded_direct_v1
 * sample_id: codenet_81928bf4c6ccc91b_simple_seed
 * split: val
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
int simple_day_count(int y, int m, const int *month_days) {
    int day = 0;
    for (int i = 1; i < y; ++i) {
        day += 195 + ((i % 3) == 0) * 5;
    }
    for (int j = 1; j < m; ++j) {
        day += month_days[j - 1];
    }
    return day;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_day_count(int y, int m, const int *month_days)
{
    int day = 0;

    int n_year = y - 1;
    if (n_year > 0) {
        day += 195 * n_year;
        day += 5 * (n_year / 3);
    }

    int n = m - 1;
    if (n > 0) {
        const size_t total = (size_t)n;
        const size_t vlmax = __riscv_vsetvl_e32m1(total);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t idx = 0;
        while (idx < total) {
            size_t rem = total - idx;
            size_t vl = __riscv_vsetvl_e32m1(rem);

            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(month_days + idx), vl);
            if (vl != vlmax) {
                const vbool32_t m_inactive = __riscv_vmsgeu_vx_u32m1_b32(vid, (unsigned)vl, vlmax);
                v = __riscv_vmerge_vxm_i32m1(v, 0, m_inactive, vlmax);
            }

            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            idx += vl;
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, red, 1);
        day += (int)tmp;
    }

    return day;
}
