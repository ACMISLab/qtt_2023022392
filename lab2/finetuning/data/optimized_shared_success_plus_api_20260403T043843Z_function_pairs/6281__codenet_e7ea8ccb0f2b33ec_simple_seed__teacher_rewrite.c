/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6281
 * Dataset record id: teacher::codenet_e7ea8ccb0f2b33ec_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e7ea8ccb0f2b33ec_simple_seed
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
long long f(long long t, const double *restrict a, int n) {
    double ceil(double);

    long long count = 0;
    for (int i = 0; i < n; ++i) {
        long long k = (long long)ceil(a[i] / (double)t) - 1;
        count += (k > 0) ? k : 0;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long f(long long t, const double *restrict a, int n)
{
    double ceil(double);

    if (n <= 0) return 0;

    const double td = (double)t;
    size_t vl = __riscv_vsetvl_e64m1((size_t)n);

    vfloat64m1_t vt = __riscv_vfmv_v_f_f64m1(td, vl);
    vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
    vfloat64m1_t vzero_f = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vuint64m1_t vall1_u = __riscv_vmv_v_x_u64m1(~0ull, vl);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl);

    size_t i = 0;
    for (; i + vl <= (size_t)n; i += vl) {
        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
        vfloat64m1_t vq = __riscv_vfdiv_vv_f64m1(va, vt, vl);

        vuint64m1_t vbits = __riscv_vreinterpret_v_f64m1_u64m1(vq);
        vuint64m1_t vexp = __riscv_vand_vx_u64m1(__riscv_vsrl_vx_u64m1(vbits, 52, vl), 0x7ffu, vl);

        vbool64_t m_small = __riscv_vmsltu_vx_u64m1_b64(vexp, 1023u, vl);
        vbool64_t m_lt1075 = __riscv_vmsltu_vx_u64m1_b64(vexp, 1075u, vl);
        vbool64_t m_mid = __riscv_vmand_mm_b64(__riscv_vmnot_m_b64(m_small, vl), m_lt1075, vl);

        vuint64m1_t vshift = __riscv_vrsub_vx_u64m1(vexp, 1075u, vl);
        vuint64m1_t vone_u = __riscv_vmv_v_x_u64m1(1u, vl);
        vuint64m1_t vmask = __riscv_vsub_vx_u64m1(__riscv_vsll_vv_u64m1(vone_u, vshift, vl), 1u, vl);
        vuint64m1_t vfrac = __riscv_vand_vv_u64m1(vbits, vmask, vl);
        vbool64_t m_frac = __riscv_vmsne_vx_u64m1_b64(vfrac, 0u, vl);

        vuint64m1_t vsign = __riscv_vsrl_vx_u64m1(vbits, 63, vl);
        vbool64_t m_pos = __riscv_vmseq_vx_u64m1_b64(vsign, 0u, vl);
        vbool64_t m_add1 = __riscv_vmand_mm_b64(m_mid, __riscv_vmand_mm_b64(m_frac, m_pos, vl), vl);

        vuint64m1_t vtrunc_bits =
            __riscv_vand_vv_u64m1(vbits, __riscv_vxor_vv_u64m1(vmask, vall1_u, vl), vl);
        vfloat64m1_t vtrunc = __riscv_vreinterpret_v_u64m1_f64m1(vtrunc_bits);
        vfloat64m1_t vplus1 = __riscv_vfadd_vf_f64m1(vtrunc, 1.0, vl);
        vfloat64m1_t vmid = __riscv_vmerge_vvm_f64m1(vtrunc, vplus1, m_add1, vl);

        vfloat64m1_t vsmall = vzero_f;
        vbool64_t m_gt0 = __riscv_vmfgt_vf_f64m1_b64(vq, 0.0, vl);
        vsmall = __riscv_vmerge_vvm_f64m1(vsmall, vone, m_gt0, vl);

        vfloat64m1_t vceil = vq;
        vceil = __riscv_vmerge_vvm_f64m1(vceil, vmid, m_mid, vl);
        vceil = __riscv_vmerge_vvm_f64m1(vceil, vsmall, m_small, vl);

        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vceil, vone, vl);
        vint64m1_t vk = __riscv_vfcvt_x_f_v_i64m1(vd, vl);
        vbool64_t mpos = __riscv_vmsgt_vx_i64m1_b64(vk, 0, vl);
        vacc = __riscv_vadd_vv_i64m1_m(mpos, vacc, vk, vl);
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vl);
    long long count = __riscv_vmv_x_s_i64m1_i64(vsum);

    for (; i < (size_t)n; ++i) {
        long long k = (long long)ceil(a[i] / td) - 1;
        if (k > 0) count += k;
    }

    return count;
}
