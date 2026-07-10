/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5782
 * Dataset record id: teacher::codenet_f05043c6ae25d7f6_simple_seed::grounded_direct_v1
 * sample_id: codenet_f05043c6ae25d7f6_simple_seed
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
double rvv_simple_seed_fp_v1(int n, long long k, const float *restrict x, float *restrict y)
{
    double ans = 0.0;
    for (int i = 0; i < n; ++i) {
        long long j = (long long)i + 1;
        while (j < k) j *= 2;
        double term = 1.0 / ((double)j / (double)(i + 1));
        ans += term;
        y[i] = x[i] + (float)term;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_simple_seed_fp_v1(int n, long long k, const float *restrict x, float *restrict y)
{
    if (n <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    int i = 0;
    if (k <= 0) {
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
            vfloat32m1_t vterm = __riscv_vfmv_v_f_f32m1(1.0f, vl);

            __riscv_vse32_v_f32m1(y + i, __riscv_vfadd_vv_f32m1(vx, vterm, vl), vl);
            vsum = __riscv_vfadd_vv_f64m2(vsum, __riscv_vfwcvt_f_f_v_f64m2(vterm, vl), vl);
            i += (int)vl;
        }
    } else {
        const uint64_t ku = (uint64_t)k;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
            vfloat32m1_t vterm = __riscv_vfmv_v_f_f32m1(1.0f, vl);

            vuint64m2_t vid = __riscv_vid_v_u64m2(vl);
            vuint64m2_t vj = __riscv_vadd_vx_u64m2(vid, (uint64_t)(i + 1), vl);

            vbool32_t m = __riscv_vmsltu_vx_u64m2_b32(vj, ku, vl);
            while (__riscv_vcpop_m_b32(m, vl) != 0) {
                vj = __riscv_vsll_vx_u64m2_m(m, vj, 1, vl);
                vterm = __riscv_vfmul_vf_f32m1_m(m, vterm, 0.5f, vl);
                m = __riscv_vmsltu_vx_u64m2_b32(vj, ku, vl);
            }

            __riscv_vse32_v_f32m1(y + i, __riscv_vfadd_vv_f32m1(vx, vterm, vl), vl);
            vsum = __riscv_vfadd_vv_f64m2(vsum, __riscv_vfwcvt_f_f_v_f64m2(vterm, vl), vl);
            i += (int)vl;
        }
    }

    vfloat64m1_t v0 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vsum, v0, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vres);
}
