/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5820
 * Dataset record id: teacher::codenet_f3b3245f393e7bd8_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3b3245f393e7bd8_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(float *restrict out, long long n, double k) {
    double ans = 0.0;
    for (long long i = 1; i <= n; ++i) {
        double temp = (double)i;
        int mv = 0;
        while (temp < k) {
            temp *= 2.0;
            mv++;
        }
        temp = (double)(1ULL << mv);
        double term = 1.0 / temp;
        out[i - 1] = (float)term;
        ans += term;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(float *restrict out, long long n, double k)
{
    if (n <= 0) {
        return 0.0;
    }

    uint64_t ku = 1;
    if ((k == k) && k > 1.0 && k < 18446744073709551616.0) {
        ku = (uint64_t)k;
        if ((double)ku < k) {
            ku += 1;
        }
        if (ku == 0) {
            ku = 1;
        }
    }

    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1(n_u);
    vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= n_u; i += vlmax) {
        vfloat32m1_t vterm = __riscv_vfmv_v_f_f32m1(1.0f, vlmax);

        vuint64m2_t vid = __riscv_vid_v_u64m2(vlmax);
        vuint64m2_t vj = __riscv_vadd_vx_u64m2(vid, (uint64_t)(i + 1), vlmax);

        vbool32_t m = __riscv_vmsltu_vx_u64m2_b32(vj, ku, vlmax);
        for (int iter = 0; iter < 64; ++iter) {
            if (__riscv_vcpop_m_b32(m, vlmax) == 0) {
                break;
            }
            vj = __riscv_vsll_vx_u64m2_m(m, vj, 1, vlmax);
            vterm = __riscv_vfmul_vf_f32m1_m(m, vterm, 0.5f, vlmax);
            m = __riscv_vmsltu_vx_u64m2_b32(vj, ku, vlmax);
        }

        __riscv_vse32_v_f32m1(out + i, vterm, vlmax);
        vsum = __riscv_vfadd_vv_f64m2(vsum, __riscv_vfwcvt_f_f_v_f64m2(vterm, vlmax), vlmax);
    }

    if (i < n_u) {
        const size_t tail = n_u - i;

        vfloat32m1_t vterm = __riscv_vfmv_v_f_f32m1(1.0f, vlmax);

        vuint64m2_t vid = __riscv_vid_v_u64m2(vlmax);
        vuint64m2_t vj = __riscv_vadd_vx_u64m2(vid, (uint64_t)(i + 1), vlmax);

        const vbool32_t m_tail = __riscv_vmsltu_vx_u64m2_b32(vid, (uint64_t)tail, vlmax);

        vbool32_t m = __riscv_vmsltu_vx_u64m2_b32(vj, ku, vlmax);
        m = __riscv_vmand_mm_b32(m, m_tail, vlmax);
        for (int iter = 0; iter < 64; ++iter) {
            if (__riscv_vcpop_m_b32(m, vlmax) == 0) {
                break;
            }
            vj = __riscv_vsll_vx_u64m2_m(m, vj, 1, vlmax);
            vterm = __riscv_vfmul_vf_f32m1_m(m, vterm, 0.5f, vlmax);
            m = __riscv_vmsltu_vx_u64m2_b32(vj, ku, vlmax);
            m = __riscv_vmand_mm_b32(m, m_tail, vlmax);
        }

        __riscv_vse32_v_f32m1_m(m_tail, out + i, vterm, vlmax);

        vfloat64m2_t vterm_d = __riscv_vfwcvt_f_f_v_f64m2(vterm, vlmax);
        const vfloat64m2_t vzero = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
        vterm_d = __riscv_vmerge_vvm_f64m2(vterm_d, vzero, m_tail, vlmax);
        vsum = __riscv_vfadd_vv_f64m2(vsum, vterm_d, vlmax);
    }

    vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vsum, v0, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vres);
}
