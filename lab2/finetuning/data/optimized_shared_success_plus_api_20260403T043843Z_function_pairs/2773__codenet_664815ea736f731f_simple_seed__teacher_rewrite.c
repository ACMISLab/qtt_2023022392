/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2773
 * Dataset record id: teacher::codenet_664815ea736f731f_simple_seed::grounded_direct_v1
 * sample_id: codenet_664815ea736f731f_simple_seed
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
void rvv_seed_prime_flags_fp(const float *restrict nums, float *restrict out, int n) {
    double sqrt(double);

    for (int idx = 0; idx < n; ++idx) {
        int num = (int)nums[idx];
        int is_prime = (num >= 2);

        if ((num & 1) == 0) {
            is_prime = (num == 2);
        }

        double sqrtNum = sqrt((double)num);
        for (int i = 3; i <= (int)sqrtNum; i += 2) {
            int divisible = (num % i == 0);
            is_prime = is_prime && !divisible;
        }

        out[idx] = is_prime ? 1.0f : 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_prime_flags_fp(const float *restrict nums, float *restrict out, int n)
{
    double sqrt(double);

    for (int idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vfloat32m1_t vnums = __riscv_vle32_v_f32m1(nums + idx, vl);
        vint32m1_t vnum = __riscv_vfcvt_x_f_v_i32m1(vnums, vl);

        vbool32_t is_prime = __riscv_vmsge_vx_i32m1_b32(vnum, 2, vl);
        vint32m1_t vnum_and1 = __riscv_vand_vx_i32m1(vnum, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vnum_and1, 0, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vnum, 2, vl);
        vbool32_t m_noteven = __riscv_vmnot_m_b32(m_even, vl);
        is_prime =
            __riscv_vmor_mm_b32(__riscv_vmand_mm_b32(is_prime, m_noteven, vl), m_eq2, vl);

        vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vnum_for_max = __riscv_vmerge_vvm_i32m1(vzero_i32, vnum, is_prime, vl);
        vint32m1_t vinit_max = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vmax = __riscv_vredmax_vs_i32m1_i32m1(vnum_for_max, vinit_max, vl);
        int max_num = __riscv_vmv_x_s_i32m1_i32(vmax);

        int limit = (int)sqrt((double)max_num);
        for (int d = 3; d <= limit; d += 2) {
            int d_sq = d * d;
            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vnum, d_sq, vl);
            vbool32_t m_need = __riscv_vmand_mm_b32(is_prime, m_ge, vl);

            vint32m1_t vmod = __riscv_vrem_vx_i32m1(vnum, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vmod, 0, vl);
            vbool32_t m_comp = __riscv_vmand_mm_b32(m_need, m_div0, vl);
            vbool32_t m_notcomp = __riscv_vmnot_m_b32(m_comp, vl);
            is_prime = __riscv_vmand_mm_b32(is_prime, m_notcomp, vl);
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
        vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vzero, vone, is_prime, vl);
        __riscv_vse32_v_f32m1(out + idx, vout, vl);

        idx += (int)vl;
    }
}
