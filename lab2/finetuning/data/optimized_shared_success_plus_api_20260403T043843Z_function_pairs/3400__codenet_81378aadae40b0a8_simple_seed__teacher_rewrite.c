/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3400
 * Dataset record id: teacher::codenet_81378aadae40b0a8_simple_seed::grounded_direct_v1
 * sample_id: codenet_81378aadae40b0a8_simple_seed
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
void rvv_seed_isprime_f32(const float *restrict in, float *restrict out, int n) {
    for (int idx = 0; idx < n; ++idx) {
        long long x = (long long)in[idx];
        long long s = (long long)__builtin_sqrt((double)x);

        int prime = 1;
        for (long long d = 2; d <= s; ++d) {
            prime = prime && ((x % d) != 0);
        }

        out[idx] = prime ? 1.0f : 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_isprime_f32(const float *restrict in, float *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat64m2_t vdin = __riscv_vfwcvt_f_f_v_f64m2(vin, vl);
        vint64m2_t vx = __riscv_vfcvt_x_f_v_i64m2(vdin, vl);

        vfloat64m2_t vxd = __riscv_vfcvt_f_x_v_f64m2(vx, vl);
        vfloat64m2_t vsqrtd = __riscv_vfsqrt_v_f64m2(vxd, vl);
        vint64m2_t vs = __riscv_vfcvt_x_f_v_i64m2(vsqrtd, vl);

        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vmaxv = __riscv_vredmax_vs_i64m2_i64m1(vs, vinit, vl);
        int64_t max_buf[1];
        __riscv_vse64_v_i64m1(max_buf, vmaxv, 1);
        long long max_s = (long long)max_buf[0];

        vbool32_t prime = __riscv_vmseq_vv_i64m2_b32(vx, vx, vl);
        for (long long d = 2; d <= max_s; ++d) {
            vbool32_t m_s_lt_d = __riscv_vmslt_vx_i64m2_b32(vs, d, vl);
            vbool32_t m_d_le_s = __riscv_vmnot_m_b32(m_s_lt_d, vl);

            vint64m2_t vrem = __riscv_vrem_vx_i64m2(vx, d, vl);
            vbool32_t m_nonzero = __riscv_vmsne_vx_i64m2_b32(vrem, 0, vl);

            vbool32_t m_not_active = __riscv_vmnot_m_b32(m_d_le_s, vl);
            vbool32_t m_keep = __riscv_vmor_mm_b32(m_nonzero, m_not_active, vl);
            prime = __riscv_vmand_mm_b32(prime, m_keep, vl);
        }

        vfloat32m1_t vout = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vout = __riscv_vfmerge_vfm_f32m1(vout, 1.0f, prime, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);

        i += (int)vl;
    }
}
