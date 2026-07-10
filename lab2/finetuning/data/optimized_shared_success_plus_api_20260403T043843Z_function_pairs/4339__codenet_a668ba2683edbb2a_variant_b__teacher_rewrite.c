/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4339
 * Dataset record id: teacher::codenet_a668ba2683edbb2a_variant_b::grounded_direct_v1
 * sample_id: codenet_a668ba2683edbb2a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void oriented_patch_covariance(const double x[3][2], const double src[8][8], int row0, int col0, int h, int w, double cov[2][2])
{
    double y[3][2];
    for (int i = 0; i < 3; ++i) {
        y[i][0] = x[i][0];
        y[i][1] = x[i][1];
    }

    for (int i = 0; i < 3; ++i) {
        y[i][0] -= y[2][0];
        y[i][1] -= y[2][1];
    }

    double s = y[0][0] * y[1][1] - y[0][1] * y[1][0];
    if (s < 0.0) {
        double t0 = y[0][0];
        double t1 = y[0][1];
        y[0][0] = y[1][0];
        y[0][1] = y[1][1];
        y[1][0] = t0;
        y[1][1] = t1;
        s = -s;
    }

    cov[0][0] = 0.0;
    cov[0][1] = 0.0;
    cov[1][0] = 0.0;
    cov[1][1] = 0.0;

    double inv_s = 1.0 / (s + 1e-12);

    for (int r = 0; r < h; ++r) {
        int rr = row0 + r;
        if (rr <= 0 || rr >= 7) {
            continue;
        }

        for (int c = 0; c < w; ++c) {
            int cc = col0 + c;
            if (cc <= 0 || cc >= 7) {
                continue;
            }

            double gx = src[rr][cc + 1] - src[rr][cc - 1];
            double gy = src[rr + 1][cc] - src[rr - 1][cc];

            double u = y[0][0] * (double)r + y[0][1] * (double)c;
            double v = y[1][0] * (double)r + y[1][1] * (double)c;
            double weight = (1.0 + u * u + v * v) * inv_s;

            cov[0][0] += weight * gx * gx;
            cov[0][1] += weight * gx * gy;
            cov[1][0] += weight * gy * gx;
            cov[1][1] += weight * gy * gy;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void oriented_patch_covariance(const double x[3][2], const double src[8][8], int row0, int col0, int h, int w, double cov[2][2])
{
    double y[3][2];
    for (int i = 0; i < 3; ++i) {
        y[i][0] = x[i][0];
        y[i][1] = x[i][1];
    }

    for (int i = 0; i < 3; ++i) {
        y[i][0] -= y[2][0];
        y[i][1] -= y[2][1];
    }

    double s = y[0][0] * y[1][1] - y[0][1] * y[1][0];
    if (s < 0.0) {
        double t0 = y[0][0];
        double t1 = y[0][1];
        y[0][0] = y[1][0];
        y[0][1] = y[1][1];
        y[1][0] = t0;
        y[1][1] = t1;
        s = -s;
    }

    cov[0][0] = 0.0;
    cov[0][1] = 0.0;
    cov[1][0] = 0.0;
    cov[1][1] = 0.0;

    double inv_s = 1.0 / (s + 1e-12);

    int r_start = 0;
    int r_end = h;
    int min_r = 1 - row0;
    int max_r = 7 - row0;
    if (r_start < min_r) r_start = min_r;
    if (r_end > max_r) r_end = max_r;

    int c_start = 0;
    int c_end = w;
    int min_c = 1 - col0;
    int max_c = 7 - col0;
    if (c_start < min_c) c_start = min_c;
    if (c_end > max_c) c_end = max_c;

    if (r_start >= r_end || c_start >= c_end) {
        return;
    }

    int n = c_end - c_start;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc00 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vacc01 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vacc11 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
    vfloat64m1_t vid_f = __riscv_vfcvt_f_xu_v_f64m1(vid, vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int r = r_start; r < r_end; ++r) {
        int rr = row0 + r;
        double ur = y[0][0] * (double)r;
        double vr = y[1][0] * (double)r;

        int off = 0;
        while (off < n) {
            int remaining = n - off;
            int cc0 = col0 + (c_start + off);
            if (remaining >= (int)vlmax) {
                vfloat64m1_t vc = __riscv_vfadd_vf_f64m1(vid_f, (double)(c_start + off), vlmax);

                vfloat64m1_t vleft = __riscv_vle64_v_f64m1(&src[rr][cc0 - 1], vlmax);
                vfloat64m1_t vright = __riscv_vle64_v_f64m1(&src[rr][cc0 + 1], vlmax);
                vfloat64m1_t vup = __riscv_vle64_v_f64m1(&src[rr - 1][cc0], vlmax);
                vfloat64m1_t vdown = __riscv_vle64_v_f64m1(&src[rr + 1][cc0], vlmax);

                vfloat64m1_t vgx = __riscv_vfsub_vv_f64m1(vright, vleft, vlmax);
                vfloat64m1_t vgy = __riscv_vfsub_vv_f64m1(vdown, vup, vlmax);

                vfloat64m1_t vu = __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(vc, y[0][1], vlmax), ur, vlmax);
                vfloat64m1_t vv = __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(vc, y[1][1], vlmax), vr, vlmax);

                vfloat64m1_t vtmp = __riscv_vfadd_vv_f64m1(__riscv_vfmul_vv_f64m1(vu, vu, vlmax),
                                                           __riscv_vfmul_vv_f64m1(vv, vv, vlmax), vlmax);
                vtmp = __riscv_vfadd_vf_f64m1(vtmp, 1.0, vlmax);
                vfloat64m1_t vweight = __riscv_vfmul_vf_f64m1(vtmp, inv_s, vlmax);

                vfloat64m1_t wgxx = __riscv_vfmul_vv_f64m1(vweight, __riscv_vfmul_vv_f64m1(vgx, vgx, vlmax), vlmax);
                vfloat64m1_t wgxgy = __riscv_vfmul_vv_f64m1(vweight, __riscv_vfmul_vv_f64m1(vgx, vgy, vlmax), vlmax);
                vfloat64m1_t wgyy = __riscv_vfmul_vv_f64m1(vweight, __riscv_vfmul_vv_f64m1(vgy, vgy, vlmax), vlmax);

                vacc00 = __riscv_vfadd_vv_f64m1(vacc00, wgxx, vlmax);
                vacc01 = __riscv_vfadd_vv_f64m1(vacc01, wgxgy, vlmax);
                vacc11 = __riscv_vfadd_vv_f64m1(vacc11, wgyy, vlmax);
                off += (int)vlmax;
            } else {
                vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)remaining, vlmax);

                vfloat64m1_t vc = __riscv_vfadd_vf_f64m1(vid_f, (double)(c_start + off), vlmax);

                vfloat64m1_t vleft = __riscv_vle64_v_f64m1_m(m, &src[rr][cc0 - 1], vlmax);
                vfloat64m1_t vright = __riscv_vle64_v_f64m1_m(m, &src[rr][cc0 + 1], vlmax);
                vfloat64m1_t vup = __riscv_vle64_v_f64m1_m(m, &src[rr - 1][cc0], vlmax);
                vfloat64m1_t vdown = __riscv_vle64_v_f64m1_m(m, &src[rr + 1][cc0], vlmax);

                vleft = __riscv_vmerge_vvm_f64m1(vzero, vleft, m, vlmax);
                vright = __riscv_vmerge_vvm_f64m1(vzero, vright, m, vlmax);
                vup = __riscv_vmerge_vvm_f64m1(vzero, vup, m, vlmax);
                vdown = __riscv_vmerge_vvm_f64m1(vzero, vdown, m, vlmax);

                vfloat64m1_t vgx = __riscv_vfsub_vv_f64m1(vright, vleft, vlmax);
                vfloat64m1_t vgy = __riscv_vfsub_vv_f64m1(vdown, vup, vlmax);

                vfloat64m1_t vu = __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(vc, y[0][1], vlmax), ur, vlmax);
                vfloat64m1_t vv = __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(vc, y[1][1], vlmax), vr, vlmax);

                vfloat64m1_t vtmp = __riscv_vfadd_vv_f64m1(__riscv_vfmul_vv_f64m1(vu, vu, vlmax),
                                                           __riscv_vfmul_vv_f64m1(vv, vv, vlmax), vlmax);
                vtmp = __riscv_vfadd_vf_f64m1(vtmp, 1.0, vlmax);
                vfloat64m1_t vweight = __riscv_vfmul_vf_f64m1(vtmp, inv_s, vlmax);
                vweight = __riscv_vmerge_vvm_f64m1(vzero, vweight, m, vlmax);

                vfloat64m1_t wgxx = __riscv_vfmul_vv_f64m1(vweight, __riscv_vfmul_vv_f64m1(vgx, vgx, vlmax), vlmax);
                vfloat64m1_t wgxgy = __riscv_vfmul_vv_f64m1(vweight, __riscv_vfmul_vv_f64m1(vgx, vgy, vlmax), vlmax);
                vfloat64m1_t wgyy = __riscv_vfmul_vv_f64m1(vweight, __riscv_vfmul_vv_f64m1(vgy, vgy, vlmax), vlmax);

                vacc00 = __riscv_vfadd_vv_f64m1(vacc00, wgxx, vlmax);
                vacc01 = __riscv_vfadd_vv_f64m1(vacc01, wgxgy, vlmax);
                vacc11 = __riscv_vfadd_vv_f64m1(vacc11, wgyy, vlmax);
                break;
            }
        }
    }

    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    double cov00 = __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vacc00, vinit, vlmax));
    double cov01 = __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vacc01, vinit, vlmax));
    double cov11 = __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vacc11, vinit, vlmax));

    cov[0][0] = cov00;
    cov[0][1] = cov01;
    cov[1][0] = cov01;
    cov[1][1] = cov11;
}
