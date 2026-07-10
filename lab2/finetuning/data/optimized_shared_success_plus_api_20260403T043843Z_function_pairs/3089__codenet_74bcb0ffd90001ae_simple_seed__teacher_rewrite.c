/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3089
 * Dataset record id: teacher::codenet_74bcb0ffd90001ae_simple_seed::grounded_direct_v1
 * sample_id: codenet_74bcb0ffd90001ae_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(double *restrict out, int n, long long k)
{
    if (n <= 0) return 0.0;

    long double die = (double)1.0 / (double)n;
    long double ans = 0.0L;

    for (int idx = 0; idx < n; ++idx) {
        long long i = (long long)idx + 1;
        long long num = i, cnt = 0;
        double toss = 1.0;

        while (num < k) {
            num *= 2;
            cnt++;
            toss *= 0.5;
        }

        {
            long double term = die * (long double)toss;
            ans += term;
            out[idx] = (double)term;
        }
    }

    return (double)ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(double *restrict out, int n, long long k)
{
    if (n <= 0) return 0.0;

    const double die = 1.0 / (double)n;
    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    if (k <= 0) {
        for (int idx = 0; idx < n;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - idx));
            vfloat64m1_t vterm = __riscv_vfmv_v_f_f64m1(die, vl);
            __riscv_vse64_v_f64m1(out + idx, vterm, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vterm, vl);
            idx += (int)vl;
        }
    } else {
        const uint64_t kk = (uint64_t)k;
        for (int idx = 0; idx < n;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - idx));

            vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
            vuint64m1_t vnum = __riscv_vadd_vx_u64m1(vid, (uint64_t)idx + 1u, vl);
            vfloat64m1_t vtoss = __riscv_vfmv_v_f_f64m1(1.0, vl);

            vbool64_t active = __riscv_vmsltu_vx_u64m1_b64(vnum, kk, vl);
            while (__riscv_vcpop_m_b64(active, vl) != 0) {
                vnum = __riscv_vsll_vx_u64m1_m(active, vnum, 1, vl);
                vtoss = __riscv_vfmul_vf_f64m1_m(active, vtoss, 0.5, vl);
                active = __riscv_vmsltu_vx_u64m1_b64(vnum, kk, vl);
            }

            vfloat64m1_t vterm = __riscv_vfmul_vf_f64m1(vtoss, die, vl);
            __riscv_vse64_v_f64m1(out + idx, vterm, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vterm, vl);
            idx += (int)vl;
        }
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vres);
}
