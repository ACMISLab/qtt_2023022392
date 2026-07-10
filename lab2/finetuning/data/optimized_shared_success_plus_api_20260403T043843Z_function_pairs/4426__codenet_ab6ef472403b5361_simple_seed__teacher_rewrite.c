/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4426
 * Dataset record id: teacher::codenet_ab6ef472403b5361_simple_seed::grounded_direct_v1
 * sample_id: codenet_ab6ef472403b5361_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void codenet_simple_seed_fp_v1(const float *restrict x, float *restrict y, int n)
{
    if (n <= 0) return;

    for (int idx = 0; idx < n; ++idx) {
        float fv = x[idx];

        int ok = (fv == fv) & (fv >= -2147483648.0f) & (fv <= 2147483647.0f);
        int ni = ok ? (int)fv : 0;
        ok = ok & (fv == (float)ni);

        long long nn = (long long)ni;
        unsigned long long un = (nn < 0) ? (unsigned long long)(-nn) : (unsigned long long)nn;

        int prime = ok;
        prime = prime & (un > 1ULL);
        prime = prime & ((un <= 3ULL) | (((un & 1ULL) != 0ULL) & (un % 3ULL != 0ULL)));

        if (prime && un > 3ULL) {
            for (unsigned long long i = 5ULL; (i * i <= un) && prime; i += 6ULL) {
                prime = prime & ((un % i != 0ULL) & (un % (i + 2ULL) != 0ULL));
            }
        }

        y[idx] = prime ? 1.0f : 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const float *restrict x, float *restrict y, int n)
{
    if (n <= 0) return;

    for (int idx = 0; idx < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + idx, vl);

        vbool32_t m_notnan = __riscv_vmfeq_vv_f32m1_b32(vx, vx, vl);
        vbool32_t m_ge_min = __riscv_vmfge_vf_f32m1_b32(vx, -2147483648.0f, vl);
        vbool32_t m_le_max = __riscv_vmfle_vf_f32m1_b32(vx, 2147483647.0f, vl);
        vbool32_t m_ok = __riscv_vmand_mm_b32(m_notnan, __riscv_vmand_mm_b32(m_ge_min, m_le_max, vl), vl);

        vint32m1_t v_ni = __riscv_vfcvt_x_f_v_i32m1(vx, vl);
        v_ni = __riscv_vmerge_vxm_i32m1(v_ni, 0, __riscv_vmnot_m_b32(m_ok, vl), vl);

        vfloat32m1_t v_fni = __riscv_vfcvt_f_x_v_f32m1(v_ni, vl);
        vbool32_t m_is_int = __riscv_vmfeq_vv_f32m1_b32(vx, v_fni, vl);
        m_ok = __riscv_vmand_mm_b32(m_ok, m_is_int, vl);

        vint32m1_t v_sign = __riscv_vsra_vx_i32m1(v_ni, 31, vl);
        vuint32m1_t v_mask = __riscv_vreinterpret_v_i32m1_u32m1(v_sign);
        vuint32m1_t v_u = __riscv_vreinterpret_v_i32m1_u32m1(v_ni);
        vuint32m1_t v_un = __riscv_vxor_vv_u32m1(v_u, v_mask, vl);
        v_un = __riscv_vsub_vv_u32m1(v_un, v_mask, vl);

        vbool32_t m_prime = m_ok;
        vbool32_t m_gt1 = __riscv_vmsgtu_vx_u32m1_b32(v_un, 1, vl);
        m_prime = __riscv_vmand_mm_b32(m_prime, m_gt1, vl);

        vbool32_t m_le3 = __riscv_vmsleu_vx_u32m1_b32(v_un, 3, vl);
        vuint32m1_t v_and1 = __riscv_vand_vx_u32m1(v_un, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(v_and1, 0, vl);
        vuint32m1_t v_rem3 = __riscv_vremu_vx_u32m1(v_un, 3, vl);
        vbool32_t m_rem3ne0 = __riscv_vmsne_vx_u32m1_b32(v_rem3, 0, vl);
        vbool32_t m_cond = __riscv_vmor_mm_b32(m_le3, __riscv_vmand_mm_b32(m_odd, m_rem3ne0, vl), vl);
        m_prime = __riscv_vmand_mm_b32(m_prime, m_cond, vl);

        for (unsigned i = 5U;; i += 6U) {
            unsigned i2 = i * i;
            vbool32_t m_ge_i2 = __riscv_vmsgeu_vx_u32m1_b32(v_un, i2, vl);
            vbool32_t m_active = __riscv_vmand_mm_b32(m_prime, m_ge_i2, vl);
            if (__riscv_vcpop_m_b32(m_active, vl) == 0) break;

            vuint32m1_t v_rem = __riscv_vremu_vx_u32m1(v_un, i, vl);
            vbool32_t m_div = __riscv_vmseq_vx_u32m1_b32(v_rem, 0, vl);
            vuint32m1_t v_rem2 = __riscv_vremu_vx_u32m1(v_un, i + 2U, vl);
            vbool32_t m_div2 = __riscv_vmseq_vx_u32m1_b32(v_rem2, 0, vl);
            vbool32_t m_comp = __riscv_vmand_mm_b32(m_active, __riscv_vmor_mm_b32(m_div, m_div2, vl), vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_comp, vl), vl);
        }

        vint32m1_t v_out_i = __riscv_vmv_v_x_i32m1(0, vl);
        v_out_i = __riscv_vmerge_vxm_i32m1(v_out_i, 1, m_prime, vl);
        vfloat32m1_t v_out = __riscv_vfcvt_f_x_v_f32m1(v_out_i, vl);
        __riscv_vse32_v_f32m1(y + idx, v_out, vl);

        idx += (int)vl;
    }
}
