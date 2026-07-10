/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6048
 * Dataset record id: teacher::codenet_3fd56706c5172b0f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3fd56706c5172b0f_simple_seed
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
int update_ans_from_flags(const int *y, int m, int d) {
    int ans = (*(y + m) != 0) ? (20 - d) : (19 - d);
    for (int i = m + 1; i <= 10; ++i) {
        ans += (*(y + i) != 0) ? 20 : 19;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_ans_from_flags(const int *y, int m, int d)
{
    int ans = (y[m] != 0) ? (20 - d) : (19 - d);

    int start = m + 1;
    if (start <= 10) {
        int n = 11 - start;
        const int32_t *p = (const int32_t *)y + start;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);

            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(19, vl);
            vcontrib = __riscv_vadd_vx_i32m1_m(m_nz, vcontrib, 1, vl);

            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vcontrib, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        ans += (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    }

    return ans;
}
