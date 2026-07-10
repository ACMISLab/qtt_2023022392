/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1599
 * Dataset record id: teacher::codenet_3911e7815b67a210_simple_seed::grounded_direct_v1
 * sample_id: codenet_3911e7815b67a210_simple_seed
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
void primeFactors_simple_seed_fp_v1(const float *restrict a_in, int n, float *restrict reduced_out, float *restrict factor_count_out) {
    for (int idx = 0; idx < n; ++idx) {
        float a = a_in[idx];
        if (a < 0.0f) a = -a;

        float count = 0.0f;

        if (a >= 2.0f) {
            float sqrtA = __builtin_sqrtf(a);
            for (int i = 2; (float)i <= sqrtA + 1e-10f; ++i) {
                float di = (float)i;
                while (__builtin_fmodf(a, di) == 0.0f) {
                    count += 1.0f;
                    a /= di;
                }
            }
            if (a > sqrtA) {
                count += 1.0f;
            }
        }

        reduced_out[idx] = a;
        factor_count_out[idx] = count;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void primeFactors_simple_seed_fp_v1(const float *restrict a_in, int n, float *restrict reduced_out, float *restrict factor_count_out)
{
    for (int idx = 0; idx < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

        vfloat32m1_t va = __riscv_vle32_v_f32m1(a_in + idx, vl);
        va = __riscv_vfsgnjx_vv_f32m1(va, va, vl);

        vfloat32m1_t vcount = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vbool32_t m_active = __riscv_vmfge_vf_f32m1_b32(va, 2.0f, vl);

        vfloat32m1_t vsqrt = __riscv_vfsqrt_v_f32m1(va, vl);
        vfloat32m1_t vlimit = __riscv_vfadd_vf_f32m1(vsqrt, 1e-10f, vl);

        for (int i = 2;; ++i) {
            float di = (float)i;
            vbool32_t m_le = __riscv_vmfge_vf_f32m1_b32(vlimit, di, vl);
            vbool32_t m_i = __riscv_vmand_mm_b32(m_active, m_le, vl);
            if (__riscv_vcpop_m_b32(m_i, vl) == 0) {
                break;
            }

            vfloat32m1_t vq = __riscv_vfdiv_vf_f32m1(va, di, vl);
            vint32m1_t vqi = __riscv_vfcvt_rtz_x_f_v_i32m1(vq, vl);
            vfloat32m1_t vqf = __riscv_vfcvt_f_x_v_f32m1(vqi, vl);
            vfloat32m1_t vprod = __riscv_vfmul_vf_f32m1(vqf, di, vl);
            vfloat32m1_t vrem = __riscv_vfsub_vv_f32m1(va, vprod, vl);

            vbool32_t m_rem0 = __riscv_vmfeq_vf_f32m1_b32(vrem, 0.0f, vl);
            vbool32_t m_div = __riscv_vmand_mm_b32(m_i, m_rem0, vl);

            while (__riscv_vcpop_m_b32(m_div, vl) != 0) {
                vfloat32m1_t va_div = __riscv_vfdiv_vf_f32m1(va, di, vl);
                va = __riscv_vmerge_vvm_f32m1(va, va_div, m_div, vl);

                vfloat32m1_t vc_inc = __riscv_vfadd_vf_f32m1(vcount, 1.0f, vl);
                vcount = __riscv_vmerge_vvm_f32m1(vcount, vc_inc, m_div, vl);

                vq = __riscv_vfdiv_vf_f32m1(va, di, vl);
                vqi = __riscv_vfcvt_rtz_x_f_v_i32m1(vq, vl);
                vqf = __riscv_vfcvt_f_x_v_f32m1(vqi, vl);
                vprod = __riscv_vfmul_vf_f32m1(vqf, di, vl);
                vrem = __riscv_vfsub_vv_f32m1(va, vprod, vl);
                m_rem0 = __riscv_vmfeq_vf_f32m1_b32(vrem, 0.0f, vl);
                m_div = __riscv_vmand_mm_b32(m_i, m_rem0, vl);
            }
        }

        vbool32_t m_gt = __riscv_vmfgt_vv_f32m1_b32(va, vsqrt, vl);
        vbool32_t m_add = __riscv_vmand_mm_b32(m_active, m_gt, vl);
        if (__riscv_vcpop_m_b32(m_add, vl) != 0) {
            vfloat32m1_t vc_inc = __riscv_vfadd_vf_f32m1(vcount, 1.0f, vl);
            vcount = __riscv_vmerge_vvm_f32m1(vcount, vc_inc, m_add, vl);
        }

        __riscv_vse32_v_f32m1(reduced_out + idx, va, vl);
        __riscv_vse32_v_f32m1(factor_count_out + idx, vcount, vl);
        idx += (int)vl;
    }
}
