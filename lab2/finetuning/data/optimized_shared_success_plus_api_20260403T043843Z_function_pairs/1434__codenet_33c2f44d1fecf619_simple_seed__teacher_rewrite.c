/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1434
 * Dataset record id: teacher::codenet_33c2f44d1fecf619_simple_seed::grounded_direct_v1
 * sample_id: codenet_33c2f44d1fecf619_simple_seed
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
void prime(int n, const int *x, int *p) {
    int i = 0;
    while (i < n) {
        int v = x[i];
        p[i] = (v == 2) | ((v > 2) & (v & 1));
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime(int n, const int *x, int *p)
{
    int max_x = 0;
    for (int k = 0; k < n; ++k) {
        int v = x[k];
        if (v > max_x) {
            max_x = v;
        }
    }
    int limit = 0;
    if (max_x >= 4) {
        limit = (int)sqrt((double)max_x);
        while ((long long)(limit + 1) * (long long)(limit + 1) <= (long long)max_x) {
            ++limit;
        }
        while ((long long)limit * (long long)limit > (long long)max_x) {
            --limit;
        }
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, (int32_t)2, vl);
        vbool32_t m_eq3 = __riscv_vmseq_vx_i32m1_b32(vx, (int32_t)3, vl);
        vbool32_t m_small_prime = __riscv_vmor_mm_b32(m_eq2, m_eq3, vl);
        vbool32_t m_gt3 = __riscv_vmsgt_vx_i32m1_b32(vx, (int32_t)3, vl);

        vint32m1_t v_lsb = __riscv_vand_vx_i32m1(vx, (int32_t)1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(v_lsb, (int32_t)0, vl);

        vbool32_t m_gt3_odd = __riscv_vmand_mm_b32(m_gt3, m_odd, vl);
        vbool32_t m_init_prime = __riscv_vmor_mm_b32(m_small_prime, m_gt3_odd, vl);

        vint32m1_t vprime = __riscv_vmv_v_x_i32m1((int32_t)0, vl);
        vprime = __riscv_vmerge_vxm_i32m1(vprime, (int32_t)1, m_init_prime, vl);

        if (limit >= 3) {
            for (int d = 3; d <= limit; d += 2) {
                const int32_t d_sq = (int32_t)(d * d);
                vbool32_t m_still = __riscv_vmseq_vx_i32m1_b32(vprime, (int32_t)1, vl);
                vbool32_t m_ge = __riscv_vmsgt_vx_i32m1_b32(vx, (int32_t)(d_sq - 1), vl);
                vbool32_t m_do = __riscv_vmand_mm_b32(m_still, m_ge, vl);

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, (int32_t)d, vl);
                vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, (int32_t)0, vl);
                m_div = __riscv_vmand_mm_b32(m_div, m_do, vl);

                vprime = __riscv_vmerge_vxm_i32m1(vprime, (int32_t)0, m_div, vl);
            }
        }

        __riscv_vse32_v_i32m1((int32_t *)(p + i), vprime, vl);
        i += (int)vl;
    }
}
