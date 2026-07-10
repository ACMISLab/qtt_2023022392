/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0984
 * Dataset record id: teacher::codenet_2188683dd9698109_simple_seed::grounded_direct_v1
 * sample_id: codenet_2188683dd9698109_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict xs, const float *restrict ys, int n, int l)
{
    double sqrt(double);

    if (n <= 0 || l < 0 || l >= n) return 0.0;

    double total_x = 0.0, total_y = 0.0;
    for (int k = 0; k < n; ++k) {
        total_x += (double)xs[k];
        total_y += (double)ys[k];
    }

    double win_x = 0.0, win_y = 0.0;
    double ans = 0.0;

    for (int r = l; r < n; ++r) {
        win_x += (double)xs[r];
        win_y += (double)ys[r];

        double rx1 = win_x, ry1 = win_y;
        double rx2 = total_x - win_x, ry2 = total_y - win_y;

        double m1 = sqrt(rx1 * rx1 + ry1 * ry1);
        double m2 = sqrt(rx2 * rx2 + ry2 * ry2);

        ans = (ans > m1) ? ans : m1;
        ans = (ans > m2) ? ans : m2;
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict xs, const float *restrict ys, int n, int l)
{
    double sqrt(double);

    if (n <= 0 || l < 0 || l >= n) return 0.0;

    const size_t N = (size_t)n;

    size_t vl_acc = __riscv_vsetvl_e32m1(N);
    __riscv_vsetvl_e64m2(vl_acc);
    vfloat64m2_t vacc_x = __riscv_vfmv_v_f_f64m2(0.0, vl_acc);
    vfloat64m2_t vacc_y = __riscv_vfmv_v_f_f64m2(0.0, vl_acc);

    size_t i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e32m1(N - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(xs + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(ys + i, vl);

        __riscv_vsetvl_e64m2(vl);
        vfloat64m2_t vx64 = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
        vfloat64m2_t vy64 = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);

        vacc_x = __riscv_vfadd_vv_f64m2(vacc_x, vx64, vl);
        vacc_y = __riscv_vfadd_vv_f64m2(vacc_y, vy64, vl);

        i += vl;
    }

    __riscv_vsetvl_e64m1(1);
    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);

    __riscv_vsetvl_e64m2(vl_acc);
    vfloat64m1_t red_x = __riscv_vfredusum_vs_f64m2_f64m1(vacc_x, vzero1, vl_acc);
    vfloat64m1_t red_y = __riscv_vfredusum_vs_f64m2_f64m1(vacc_y, vzero1, vl_acc);
    double total_x = __riscv_vfmv_f_s_f64m1_f64(red_x);
    double total_y = __riscv_vfmv_f_s_f64m1_f64(red_y);

    const size_t L = (size_t)l;
    const size_t m = N - L;

    size_t vl_scan = __riscv_vsetvl_e32m1(m);
    __riscv_vsetvl_e64m2(vl_scan);
    vfloat64m2_t vmax = __riscv_vfmv_v_f_f64m2(0.0, vl_scan);

    double carry_x = 0.0;
    double carry_y = 0.0;

    size_t pos = 0;
    while (pos < m) {
        size_t vl = __riscv_vsetvl_e32m1(m - pos);

        vfloat32m1_t vxf = __riscv_vle32_v_f32m1(xs + L + pos, vl);
        vfloat32m1_t vyf = __riscv_vle32_v_f32m1(ys + L + pos, vl);

        __riscv_vsetvl_e64m2(vl);
        vfloat64m2_t vx = __riscv_vfwcvt_f_f_v_f64m2(vxf, vl);
        vfloat64m2_t vy = __riscv_vfwcvt_f_f_v_f64m2(vyf, vl);

        vfloat64m2_t sx = vx;
        vfloat64m2_t sy = vy;
        vfloat64m2_t vz = __riscv_vfmv_v_f_f64m2(0.0, vl);

        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vfloat64m2_t tx = __riscv_vslideup_vx_f64m2(vz, sx, shift, vl);
            vfloat64m2_t ty = __riscv_vslideup_vx_f64m2(vz, sy, shift, vl);
            sx = __riscv_vfadd_vv_f64m2(sx, tx, vl);
            sy = __riscv_vfadd_vv_f64m2(sy, ty, vl);
        }

        sx = __riscv_vfadd_vf_f64m2(sx, carry_x, vl);
        sy = __riscv_vfadd_vf_f64m2(sy, carry_y, vl);

        vfloat64m2_t rx2 = __riscv_vfrsub_vf_f64m2(sx, total_x, vl);
        vfloat64m2_t ry2 = __riscv_vfrsub_vf_f64m2(sy, total_y, vl);

        vfloat64m2_t m1_sq = __riscv_vfmul_vv_f64m2(sx, sx, vl);
        vfloat64m2_t t1 = __riscv_vfmul_vv_f64m2(sy, sy, vl);
        m1_sq = __riscv_vfadd_vv_f64m2(m1_sq, t1, vl);
        vfloat64m2_t m1 = __riscv_vfsqrt_v_f64m2(m1_sq, vl);

        vfloat64m2_t m2_sq = __riscv_vfmul_vv_f64m2(rx2, rx2, vl);
        vfloat64m2_t t2 = __riscv_vfmul_vv_f64m2(ry2, ry2, vl);
        m2_sq = __riscv_vfadd_vv_f64m2(m2_sq, t2, vl);
        vfloat64m2_t m2 = __riscv_vfsqrt_v_f64m2(m2_sq, vl);

        vfloat64m2_t mmax = __riscv_vfmax_vv_f64m2(m1, m2, vl);
        vmax = __riscv_vfmax_vv_f64m2(vmax, mmax, vl);

        size_t last = vl - 1;
        vfloat64m2_t sx_last_v = __riscv_vslidedown_vx_f64m2(sx, last, vl);
        vfloat64m2_t sy_last_v = __riscv_vslidedown_vx_f64m2(sy, last, vl);
        carry_x = __riscv_vfmv_f_s_f64m2_f64(sx_last_v);
        carry_y = __riscv_vfmv_f_s_f64m2_f64(sy_last_v);

        pos += vl;
    }

    __riscv_vsetvl_e64m2(vl_scan);
    vfloat64m1_t ans_v = __riscv_vfredmax_vs_f64m2_f64m1(vmax, vzero1, vl_scan);
    double ans = __riscv_vfmv_f_s_f64m1_f64(ans_v);

    return ans;
}
