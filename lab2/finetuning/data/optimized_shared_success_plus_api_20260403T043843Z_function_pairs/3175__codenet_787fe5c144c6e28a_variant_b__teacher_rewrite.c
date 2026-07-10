/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3175
 * Dataset record id: teacher::codenet_787fe5c144c6e28a_variant_b::grounded_direct_v1
 * sample_id: codenet_787fe5c144c6e28a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void orbit_neighborhood_filter(const double *src, double *dst, int rows, int cols, double k, double l, double dt)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    double t = 0.0;
    double R = 1.0;
    const double k1 = 1.0 - k;

    for (int bi = 0; bi < rows; bi += 4, t += 4.0 * dt) {
        int i_end = bi + 4;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += 4) {
            int j_end = bj + 4;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                const double *row = src + i * cols;
                double *out_row = dst + i * cols;
                const double *up = (i > 0) ? (src + (i - 1) * cols) : 0;
                const double *down = (i + 1 < rows) ? (src + (i + 1) * cols) : 0;

                for (int j = bj; j < j_end; ++j) {
                    double phase = t + (double)(i - bi) * dt + 0.5 * (double)(j - bj) * dt;
                    double wc = R * (k1 + l * k);
                    double ws = R * (0.5 * k1 - l * k * phase);
                    double wd = R * (0.25 * k1 + l * k * phase);

                    double acc = wc * row[j];
                    double norm = wc;

                    if (up) {
                        acc += ws * up[j];
                        norm += ws;
                        if (j > 0) {
                            acc += wd * up[j - 1];
                            norm += wd;
                        }
                        if (j + 1 < cols) {
                            acc += wd * up[j + 1];
                            norm += wd;
                        }
                    }

                    if (down) {
                        acc += ws * down[j];
                        norm += ws;
                        if (j > 0) {
                            acc += wd * down[j - 1];
                            norm += wd;
                        }
                        if (j + 1 < cols) {
                            acc += wd * down[j + 1];
                            norm += wd;
                        }
                    }

                    if (j > 0) {
                        acc += ws * row[j - 1];
                        norm += ws;
                    }
                    if (j + 1 < cols) {
                        acc += ws * row[j + 1];
                        norm += ws;
                    }

                    if (norm > 1e-12 || norm < -1e-12) {
                        out_row[j] = acc / norm;
                    } else {
                        out_row[j] = row[j];
                    }
                }
            }
        }

        R *= 1.0 - 0.05 * dt * (k1 + l * k);
        if (R < 0.2) {
            R = 0.2;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void orbit_neighborhood_filter(const double *src, double *dst, int rows, int cols, double k, double l, double dt)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    double t = 0.0;
    double R = 1.0;
    const double k1 = 1.0 - k;
    const double lk = l * k;
    const double phase_step = 0.5 * dt;
    const double decay = 1.0 - 0.05 * dt * (k1 + lk);

    for (int bi = 0; bi < rows; bi += 4, t += 4.0 * dt) {
        int i_end = bi + 4;
        if (i_end > rows) {
            i_end = rows;
        }

        const double wc = R * (k1 + lk);
        const double ws_const = R * (0.5 * k1);
        const double ws_slope = -R * lk;
        const double wd_const = R * (0.25 * k1);
        const double wd_slope = R * lk;

        for (int bj = 0; bj < cols; bj += 4) {
            int j_end = bj + 4;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                const double *row = src + i * cols;
                double *out_row = dst + i * cols;
                const double *up = (i > 0) ? (src + (i - 1) * cols) : 0;
                const double *down = (i + 1 < rows) ? (src + (i + 1) * cols) : 0;

                int j = bj;
                while (j < j_end) {
                    if (j == 0) {
                        double phase = t + (double)(i - bi) * dt;
                        double ws = ws_const + ws_slope * phase;
                        double wd = wd_const + wd_slope * phase;

                        double acc = wc * row[0];
                        double norm = wc;

                        if (up) {
                            acc += ws * up[0];
                            norm += ws;
                            if (1 < cols) {
                                acc += wd * up[1];
                                norm += wd;
                            }
                        }

                        if (down) {
                            acc += ws * down[0];
                            norm += ws;
                            if (1 < cols) {
                                acc += wd * down[1];
                                norm += wd;
                            }
                        }

                        if (1 < cols) {
                            acc += ws * row[1];
                            norm += ws;
                        }

                        if (norm > 1e-12 || norm < -1e-12) {
                            out_row[0] = acc / norm;
                        } else {
                            out_row[0] = row[0];
                        }

                        j += 1;
                        continue;
                    }

                    size_t vl = __riscv_vsetvl_e64m1((size_t)(j_end - j));

                    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
                    vuint64m1_t vpos = __riscv_vadd_vx_u64m1(vid, (unsigned long)j, vl);
                    vbool64_t m_left = __riscv_vmsgtu_vx_u64m1_b64(vpos, 0u, vl);
                    vbool64_t m_right = __riscv_vmsltu_vx_u64m1_b64(vpos, (uint64_t)(cols - 1), vl);

                    vfloat64m1_t vrow = __riscv_vle64_v_f64m1(row + j, vl);
                    vfloat64m1_t vacc = __riscv_vfmul_vf_f64m1(vrow, wc, vl);
                    vfloat64m1_t vnorm = __riscv_vfmv_v_f_f64m1(wc, vl);

                    double phase_base = t + (double)(i - bi) * dt + (double)(j - bj) * phase_step;
                    vfloat64m1_t vphase = __riscv_vfmv_v_f_f64m1(phase_base, vl);
                    vfloat64m1_t vid_f = __riscv_vfcvt_f_xu_v_f64m1(vid, vl);
                    vphase = __riscv_vfadd_vv_f64m1(vphase, __riscv_vfmul_vf_f64m1(vid_f, phase_step, vl), vl);

                    vfloat64m1_t vws = __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(vphase, ws_slope, vl), ws_const, vl);
                    vfloat64m1_t vwd = __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(vphase, wd_slope, vl), wd_const, vl);

                    if (up) {
                        vfloat64m1_t vup = __riscv_vle64_v_f64m1(up + j, vl);
                        vacc = __riscv_vfadd_vv_f64m1(vacc, __riscv_vfmul_vv_f64m1(vws, vup, vl), vl);
                        vnorm = __riscv_vfadd_vv_f64m1(vnorm, vws, vl);

                        vfloat64m1_t vup_l = __riscv_vle64_v_f64m1_m(m_left, up + j - 1, vl);
                        vfloat64m1_t vup_r = __riscv_vle64_v_f64m1_m(m_right, up + j + 1, vl);

                        vfloat64m1_t vprod_l = __riscv_vfmul_vv_f64m1(vwd, vup_l, vl);
                        vfloat64m1_t vprod_r = __riscv_vfmul_vv_f64m1(vwd, vup_r, vl);
                        vacc = __riscv_vfadd_vv_f64m1_m(m_left, vacc, vprod_l, vl);
                        vacc = __riscv_vfadd_vv_f64m1_m(m_right, vacc, vprod_r, vl);
                        vnorm = __riscv_vfadd_vv_f64m1_m(m_left, vnorm, vwd, vl);
                        vnorm = __riscv_vfadd_vv_f64m1_m(m_right, vnorm, vwd, vl);
                    }

                    if (down) {
                        vfloat64m1_t vdown = __riscv_vle64_v_f64m1(down + j, vl);
                        vacc = __riscv_vfadd_vv_f64m1(vacc, __riscv_vfmul_vv_f64m1(vws, vdown, vl), vl);
                        vnorm = __riscv_vfadd_vv_f64m1(vnorm, vws, vl);

                        vfloat64m1_t vdown_l = __riscv_vle64_v_f64m1_m(m_left, down + j - 1, vl);
                        vfloat64m1_t vdown_r = __riscv_vle64_v_f64m1_m(m_right, down + j + 1, vl);

                        vfloat64m1_t vprod_l = __riscv_vfmul_vv_f64m1(vwd, vdown_l, vl);
                        vfloat64m1_t vprod_r = __riscv_vfmul_vv_f64m1(vwd, vdown_r, vl);
                        vacc = __riscv_vfadd_vv_f64m1_m(m_left, vacc, vprod_l, vl);
                        vacc = __riscv_vfadd_vv_f64m1_m(m_right, vacc, vprod_r, vl);
                        vnorm = __riscv_vfadd_vv_f64m1_m(m_left, vnorm, vwd, vl);
                        vnorm = __riscv_vfadd_vv_f64m1_m(m_right, vnorm, vwd, vl);
                    }

                    vfloat64m1_t vrow_l = __riscv_vle64_v_f64m1_m(m_left, row + j - 1, vl);
                    vfloat64m1_t vrow_r = __riscv_vle64_v_f64m1_m(m_right, row + j + 1, vl);

                    vfloat64m1_t vprod_l = __riscv_vfmul_vv_f64m1(vws, vrow_l, vl);
                    vfloat64m1_t vprod_r = __riscv_vfmul_vv_f64m1(vws, vrow_r, vl);
                    vacc = __riscv_vfadd_vv_f64m1_m(m_left, vacc, vprod_l, vl);
                    vacc = __riscv_vfadd_vv_f64m1_m(m_right, vacc, vprod_r, vl);
                    vnorm = __riscv_vfadd_vv_f64m1_m(m_left, vnorm, vws, vl);
                    vnorm = __riscv_vfadd_vv_f64m1_m(m_right, vnorm, vws, vl);

                    vbool64_t m_nz = __riscv_vmfgt_vf_f64m1_b64(__riscv_vfabs_v_f64m1(vnorm, vl), 1e-12, vl);
                    vfloat64m1_t vdiv = __riscv_vfdiv_vv_f64m1(vacc, vnorm, vl);
                    vfloat64m1_t vout = __riscv_vmerge_vvm_f64m1(vrow, vdiv, m_nz, vl);
                    __riscv_vse64_v_f64m1(out_row + j, vout, vl);

                    j += (int)vl;
                }
            }
        }

        R *= decay;
        if (R < 0.2) {
            R = 0.2;
        }
    }
}
