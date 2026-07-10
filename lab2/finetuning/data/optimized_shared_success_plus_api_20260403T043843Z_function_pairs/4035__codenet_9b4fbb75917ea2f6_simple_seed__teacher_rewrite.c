/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4035
 * Dataset record id: teacher::codenet_9b4fbb75917ea2f6_simple_seed::grounded_direct_v1
 * sample_id: codenet_9b4fbb75917ea2f6_simple_seed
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
_Bool ok(const double *restrict a, int n, double x, int k) {
    for (int i = 0; i < n; ++i) {
        double d = a[i];

        double y = d / x;
        long long yt = (long long)y;
        double ceil_y = (double)yt + ((double)yt < y);

        int k0 = (int)ceil_y - 1;

        double denom = (double)(k0 + 1);
        double r = d / denom;
        long long rt = (long long)(r + (r >= 0.0 ? 0.5 : -0.5));
        double round_r = (double)rt;

        k0 += (round_r > x);
        k -= k0;
    }

    return (k >= 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool ok(const double *restrict a, int n, double x, int k)
{
    if (n <= 0) {
        return (k >= 0);
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vd = __riscv_vle64_v_f64m1(a + i, vl);

        vfloat64m1_t vy = __riscv_vfdiv_vf_f64m1(vd, x, vl);
        vint64m1_t vyt = __riscv_vfcvt_rtz_x_f_v_i64m1(vy, vl);
        vfloat64m1_t vyt_f = __riscv_vfcvt_f_x_v_f64m1(vyt, vl);

        vbool64_t m_lt = __riscv_vmflt_vv_f64m1_b64(vyt_f, vy, vl);
        vint64m1_t vcond_i = __riscv_vmerge_vxm_i64m1(__riscv_vmv_v_x_i64m1(0, vl), 1, m_lt, vl);

        vint64m1_t vk0 = __riscv_vadd_vv_i64m1(vyt, vcond_i, vl);
        vk0 = __riscv_vadd_vx_i64m1(vk0, -1, vl);

        vfloat64m1_t vcond_f = __riscv_vfmerge_vfm_f64m1(__riscv_vfmv_v_f_f64m1(0.0, vl), 1.0, m_lt, vl);
        vfloat64m1_t vdenom = __riscv_vfadd_vv_f64m1(vyt_f, vcond_f, vl);
        vfloat64m1_t vr = __riscv_vfdiv_vv_f64m1(vd, vdenom, vl);

        vbool64_t m_ge0 = __riscv_vmfge_vf_f64m1_b64(vr, 0.0, vl);
        vfloat64m1_t vhalf = __riscv_vfmerge_vfm_f64m1(__riscv_vfmv_v_f_f64m1(-0.5, vl), 0.5, m_ge0, vl);
        vfloat64m1_t vr_adj = __riscv_vfadd_vv_f64m1(vr, vhalf, vl);

        vint64m1_t vrt = __riscv_vfcvt_rtz_x_f_v_i64m1(vr_adj, vl);
        vfloat64m1_t vround_r = __riscv_vfcvt_f_x_v_f64m1(vrt, vl);

        vbool64_t m_gt = __riscv_vmfgt_vf_f64m1_b64(vround_r, x, vl);
        vint64m1_t vinc = __riscv_vmerge_vxm_i64m1(__riscv_vmv_v_x_i64m1(0, vl), 1, m_gt, vl);
        vk0 = __riscv_vadd_vv_i64m1(vk0, vinc, vl);

        vsum = __riscv_vadd_vv_i64m1(vsum, vk0, vl);
        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);

    int64_t sum_buf[1];
    __riscv_vse64_v_i64m1(sum_buf, vred, 1);

    long long k_final = (long long)k - (long long)sum_buf[0];
    return (k_final >= 0);
}
