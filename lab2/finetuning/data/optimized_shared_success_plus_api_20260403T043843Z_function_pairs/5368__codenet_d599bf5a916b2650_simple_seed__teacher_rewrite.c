/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5368
 * Dataset record id: teacher::codenet_d599bf5a916b2650_simple_seed::grounded_direct_v1
 * sample_id: codenet_d599bf5a916b2650_simple_seed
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
int count_new_and_sum_neighbors(const int *flag_new, const int *m, int *out, int n) {
    int cnt = 0;
    for (int i = 1; i < n - 1; ++i) {
        cnt += flag_new[i] != 0;
        out[i] = m[i - 1] + m[i + 1];
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_new_and_sum_neighbors(const int *flag_new, const int *m, int *out, int n)
{
    if (n <= 2) {
        return 0;
    }

    {
        const unsigned long out_b = (unsigned long)(const void *)out;
        const unsigned long out_e = out_b + (unsigned long)n * (unsigned long)sizeof(*out);
        const unsigned long m_b = (unsigned long)(const void *)m;
        const unsigned long m_e = m_b + (unsigned long)n * (unsigned long)sizeof(*m);
        const unsigned long f_b = (unsigned long)(const void *)flag_new;
        const unsigned long f_e = f_b + (unsigned long)n * (unsigned long)sizeof(*flag_new);
        const int out_overlaps_m = !(out_e <= m_b || m_e <= out_b);
        const int out_overlaps_f = !(out_e <= f_b || f_e <= out_b);

        if (out_overlaps_m || out_overlaps_f) {
            int cnt = 0;
            for (int i = 1; i < n - 1; ++i) {
                cnt += (flag_new[i] != 0);
                out[i] = m[i - 1] + m[i + 1];
            }
            return cnt;
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int i = 1;
    while (i < n - 1) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)((n - 1) - i));

        const vint32m1_t vflag = __riscv_vle32_v_i32m1((const int32_t *)(flag_new + i), vl);
        const vbool32_t mnonzero = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, mnonzero, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vl);

        const vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(m + i - 1), vl);
        const vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(m + i + 1), vl);
        const vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vright, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vsum, vl);

        i += (int)vl;
    }

    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero32, vlmax);
    int32_t cnt = 0;
    __riscv_vse32_v_i32m1(&cnt, vred, 1);

    return cnt;
}
