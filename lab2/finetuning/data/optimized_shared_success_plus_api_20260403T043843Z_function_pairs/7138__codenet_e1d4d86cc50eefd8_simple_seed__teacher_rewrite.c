/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7138
 * Dataset record id: teacher::codenet_e1d4d86cc50eefd8_simple_seed::grounded_direct_v1
 * sample_id: codenet_e1d4d86cc50eefd8_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double path_length_perm_like(const double *X, const double *Y, const int *v, int m) {
    double sqrt(double);
    double ans = 0.0;
    for (int i = 1; i < m; ++i) {
        int a = v[i - 1];
        int b = v[i];
        double dx = X[a] - X[b];
        double dy = Y[a] - Y[b];
        ans += sqrt(dx * dx + dy * dy);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double path_length_perm_like(const double *X, const double *Y, const int *v, int m)
{
    if (m <= 1) return 0.0;

    size_t n = (size_t)(m - 1);
    size_t vl = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

    for (size_t p = 0; p < n; p += vl) {
        size_t rem = n - p;
        vbool64_t mactive = __riscv_vmsltu_vx_u64m1_b64(vid, rem, vl);

        vint32mf2_t va = __riscv_vle32_v_i32mf2_m(mactive, (const int32_t *)(v + p), vl);
        vint32mf2_t vb = __riscv_vle32_v_i32mf2_m(mactive, (const int32_t *)(v + p + 1), vl);

        vuint32mf2_t oa = __riscv_vsll_vx_u32mf2(__riscv_vreinterpret_v_i32mf2_u32mf2(va), 3, vl);
        vuint32mf2_t ob = __riscv_vsll_vx_u32mf2(__riscv_vreinterpret_v_i32mf2_u32mf2(vb), 3, vl);

        vfloat64m1_t vxa = __riscv_vluxei32_v_f64m1_m(mactive, X, oa, vl);
        vfloat64m1_t vxb = __riscv_vluxei32_v_f64m1_m(mactive, X, ob, vl);
        vfloat64m1_t vya = __riscv_vluxei32_v_f64m1_m(mactive, Y, oa, vl);
        vfloat64m1_t vyb = __riscv_vluxei32_v_f64m1_m(mactive, Y, ob, vl);

        vfloat64m1_t vdx = __riscv_vfsub_vv_f64m1(vxa, vxb, vl);
        vfloat64m1_t vdy = __riscv_vfsub_vv_f64m1(vya, vyb, vl);

        vfloat64m1_t vdx2 = __riscv_vfmul_vv_f64m1(vdx, vdx, vl);
        vfloat64m1_t vdy2 = __riscv_vfmul_vv_f64m1(vdy, vdy, vl);
        vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(vdx2, vdy2, vl);

        vfloat64m1_t vdist = __riscv_vfsqrt_v_f64m1(vsum, vl);
        vacc = __riscv_vfadd_vv_f64m1_m(mactive, vacc, vdist, vl);
    }

    vfloat64m1_t z = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t red = __riscv_vfredosum_vs_f64m1_f64m1(vacc, z, vl);
    double ans;
    __riscv_vse64_v_f64m1(&ans, red, 1);
    return ans;
}
