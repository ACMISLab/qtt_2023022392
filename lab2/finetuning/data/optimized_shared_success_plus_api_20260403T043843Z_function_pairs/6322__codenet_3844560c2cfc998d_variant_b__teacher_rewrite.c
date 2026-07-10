/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6322
 * Dataset record id: teacher::codenet_3844560c2cfc998d_variant_b::skeleton_first_v1
 * sample_id: codenet_3844560c2cfc998d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void polar_neighborhood_block_features(const double *points_xy,
                                       int count,
                                       int radial_bins,
                                       int angle_bins,
                                       double max_radius,
                                       double *polar_hist,
                                       double *smoothed_hist)
{
    int r, a, i;

    if (!polar_hist || !smoothed_hist || radial_bins <= 0 || angle_bins <= 0) {
        return;
    }

    for (r = 0; r < radial_bins; ++r) {
        for (a = 0; a < angle_bins; ++a) {
            int idx = r * angle_bins + a;
            polar_hist[idx] = 0.0;
            smoothed_hist[idx] = 0.0;
        }
    }

    if (!points_xy || count <= 0 || max_radius <= 0.0) {
        return;
    }

    {
        const double max_r2 = max_radius * max_radius;
        const double inv_max_r2 = 1.0 / max_r2;

        for (i = 0; i < count; ++i) {
            const double x = points_xy[2 * i];
            const double y = points_xy[2 * i + 1];
            const double r2 = x * x + y * y;

            if (r2 >= max_r2) {
                continue;
            }

            {
                double ax = (x >= 0.0) ? x : -x;
                double ay = (y >= 0.0) ? y : -y;
                double denom = ax + ay + 1e-12;
                double t = ay / denom;
                double phase;
                int rb;
                int ab;

                rb = (int)(r2 * inv_max_r2 * radial_bins);
                if (rb < 0) {
                    rb = 0;
                } else if (rb >= radial_bins) {
                    rb = radial_bins - 1;
                }

                if (x >= 0.0) {
                    phase = (y >= 0.0) ? t : (4.0 - t);
                } else {
                    phase = (y >= 0.0) ? (2.0 - t) : (2.0 + t);
                }

                ab = (int)((phase * 0.25) * angle_bins);
                if (ab < 0) {
                    ab = 0;
                } else if (ab >= angle_bins) {
                    ab = angle_bins - 1;
                }

                polar_hist[rb * angle_bins + ab] += 1.0;
            }
        }
    }

    for (r = 0; r < radial_bins; ++r) {
        for (a = 0; a < angle_bins; ++a) {
            double weighted_sum = 0.0;
            double weight_total = 0.0;
            int dr, da;

            for (dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= radial_bins) {
                    continue;
                }

                for (da = -1; da <= 1; ++da) {
                    int aa = a + da;
                    double w;

                    while (aa < 0) {
                        aa += angle_bins;
                    }
                    while (aa >= angle_bins) {
                        aa -= angle_bins;
                    }

                    if (dr == 0 && da == 0) {
                        w = 4.0;
                    } else if (dr == 0 || da == 0) {
                        w = 2.0;
                    } else {
                        w = 1.0;
                    }

                    weighted_sum += w * polar_hist[rr * angle_bins + aa];
                    weight_total += w;
                }
            }

            smoothed_hist[r * angle_bins + a] = weighted_sum / weight_total;
        }
    }

    for (r = 0; r < radial_bins; ++r) {
        for (a = 0; a < angle_bins; a += 4) {
            double block_sum = 0.0;
            int width = angle_bins - a;
            int t;

            if (width > 4) {
                width = 4;
            }

            for (t = 0; t < width; ++t) {
                block_sum += smoothed_hist[r * angle_bins + (a + t)];
            }

            if (block_sum > 0.0) {
                for (t = 0; t < width; ++t) {
                    int idx = r * angle_bins + (a + t);
                    smoothed_hist[idx] /= block_sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void polar_neighborhood_block_features(const double *points_xy, int count, int radial_bins, int angle_bins, double max_radius, double *polar_hist, double *smoothed_hist)
{
    int r, a, i;

    if (!polar_hist || !smoothed_hist || radial_bins <= 0 || angle_bins <= 0) {
        return;
    }

    {
        const int total_bins = radial_bins * angle_bins;
        int idx = 0;
        while (idx < total_bins) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(total_bins - idx));
            vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
            __riscv_vse64_v_f64m1(polar_hist + idx, vz, vl);
            __riscv_vse64_v_f64m1(smoothed_hist + idx, vz, vl);
            idx += (int)vl;
        }
    }

    if (!points_xy || count <= 0 || max_radius <= 0.0) {
        return;
    }

    {
        const double max_r2 = max_radius * max_radius;
        const double inv_max_r2 = 1.0 / max_r2;

        for (i = 0; i < count; ++i) {
            const double x = points_xy[2 * i];
            const double y = points_xy[2 * i + 1];
            const double r2 = x * x + y * y;

            if (r2 >= max_r2) {
                continue;
            }

            {
                double ax = (x >= 0.0) ? x : -x;
                double ay = (y >= 0.0) ? y : -y;
                double denom = ax + ay + 1e-12;
                double t = ay / denom;
                double phase;
                int rb;
                int ab;

                rb = (int)(r2 * inv_max_r2 * radial_bins);
                if (rb < 0) {
                    rb = 0;
                } else if (rb >= radial_bins) {
                    rb = radial_bins - 1;
                }

                if (x >= 0.0) {
                    phase = (y >= 0.0) ? t : (4.0 - t);
                } else {
                    phase = (y >= 0.0) ? (2.0 - t) : (2.0 + t);
                }

                ab = (int)((phase * 0.25) * angle_bins);
                if (ab < 0) {
                    ab = 0;
                } else if (ab >= angle_bins) {
                    ab = angle_bins - 1;
                }

                polar_hist[rb * angle_bins + ab] += 1.0;
            }
        }
    }

    for (r = 0; r < radial_bins; ++r) {
        if (r == 0 || r == radial_bins - 1 || angle_bins < 3) {
            for (a = 0; a < angle_bins; ++a) {
                double weighted_sum = 0.0;
                double weight_total = 0.0;
                int dr, da;

                for (dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= radial_bins) {
                        continue;
                    }

                    for (da = -1; da <= 1; ++da) {
                        int aa = a + da;
                        double w;

                        while (aa < 0) {
                            aa += angle_bins;
                        }
                        while (aa >= angle_bins) {
                            aa -= angle_bins;
                        }

                        if (dr == 0 && da == 0) {
                            w = 4.0;
                        } else if (dr == 0 || da == 0) {
                            w = 2.0;
                        } else {
                            w = 1.0;
                        }

                        weighted_sum += w * polar_hist[rr * angle_bins + aa];
                        weight_total += w;
                    }
                }

                smoothed_hist[r * angle_bins + a] = weighted_sum / weight_total;
            }
        } else {
            int rr = r;
            int base = rr * angle_bins;

            /* a = 0 (wrap) */
            {
                double weighted_sum = 0.0;
                double weight_total = 0.0;
                int dr, da;
                a = 0;

                for (dr = -1; dr <= 1; ++dr) {
                    int rrr = rr + dr;
                    if (rrr < 0 || rrr >= radial_bins) {
                        continue;
                    }
                    for (da = -1; da <= 1; ++da) {
                        int aa = a + da;
                        double w;
                        while (aa < 0) aa += angle_bins;
                        while (aa >= angle_bins) aa -= angle_bins;

                        if (dr == 0 && da == 0) w = 4.0;
                        else if (dr == 0 || da == 0) w = 2.0;
                        else w = 1.0;

                        weighted_sum += w * polar_hist[rrr * angle_bins + aa];
                        weight_total += w;
                    }
                }
                smoothed_hist[base + a] = weighted_sum / weight_total;
            }

            /* vectorized interior: a = 1 .. angle_bins-2 */
            {
                const double *row_c = polar_hist + (rr * angle_bins);
                const double *row_u = polar_hist + ((rr - 1) * angle_bins);
                const double *row_d = polar_hist + ((rr + 1) * angle_bins);
                double *out = smoothed_hist + (rr * angle_bins);

                int ai = 1;
                const int end = angle_bins - 1; /* exclusive */

                while (ai < end) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(end - ai));

                    vfloat64m1_t vc = __riscv_vle64_v_f64m1(row_c + ai, vl);
                    vfloat64m1_t vu = __riscv_vle64_v_f64m1(row_u + ai, vl);
                    vfloat64m1_t vd = __riscv_vle64_v_f64m1(row_d + ai, vl);

                    vfloat64m1_t vlc = __riscv_vle64_v_f64m1(row_c + (ai - 1), vl);
                    vfloat64m1_t vrc = __riscv_vle64_v_f64m1(row_c + (ai + 1), vl);

                    vfloat64m1_t vul = __riscv_vle64_v_f64m1(row_u + (ai - 1), vl);
                    vfloat64m1_t vur = __riscv_vle64_v_f64m1(row_u + (ai + 1), vl);
                    vfloat64m1_t vdl = __riscv_vle64_v_f64m1(row_d + (ai - 1), vl);
                    vfloat64m1_t vdr = __riscv_vle64_v_f64m1(row_d + (ai + 1), vl);

                    vfloat64m1_t vsum_ud = __riscv_vfadd_vv_f64m1(vu, vd, vl);
                    vfloat64m1_t vsum_lr = __riscv_vfadd_vv_f64m1(vlc, vrc, vl);

                    vfloat64m1_t vdiag1 = __riscv_vfadd_vv_f64m1(vul, vur, vl);
                    vfloat64m1_t vdiag2 = __riscv_vfadd_vv_f64m1(vdl, vdr, vl);
                    vfloat64m1_t vdiag = __riscv_vfadd_vv_f64m1(vdiag1, vdiag2, vl);

                    vfloat64m1_t vcenter4 = __riscv_vfmul_vf_f64m1(vc, 4.0, vl);
                    vfloat64m1_t vsides = __riscv_vfadd_vv_f64m1(vsum_ud, vsum_lr, vl);
                    vfloat64m1_t vsides2 = __riscv_vfmul_vf_f64m1(vsides, 2.0, vl);

                    vfloat64m1_t vtmp = __riscv_vfadd_vv_f64m1(vcenter4, vsides2, vl);
                    vfloat64m1_t vweighted = __riscv_vfadd_vv_f64m1(vtmp, vdiag, vl);

                    vfloat64m1_t vsm = __riscv_vfmul_vf_f64m1(vweighted, 0.0625, vl);
                    __riscv_vse64_v_f64m1(out + ai, vsm, vl);

                    ai += (int)vl;
                }
            }

            /* a = angle_bins-1 (wrap) */
            {
                double weighted_sum = 0.0;
                double weight_total = 0.0;
                int dr, da;
                a = angle_bins - 1;

                for (dr = -1; dr <= 1; ++dr) {
                    int rrr = rr + dr;
                    if (rrr < 0 || rrr >= radial_bins) {
                        continue;
                    }
                    for (da = -1; da <= 1; ++da) {
                        int aa = a + da;
                        double w;
                        while (aa < 0) aa += angle_bins;
                        while (aa >= angle_bins) aa -= angle_bins;

                        if (dr == 0 && da == 0) w = 4.0;
                        else if (dr == 0 || da == 0) w = 2.0;
                        else w = 1.0;

                        weighted_sum += w * polar_hist[rrr * angle_bins + aa];
                        weight_total += w;
                    }
                }
                smoothed_hist[base + a] = weighted_sum / weight_total;
            }
        }
    }

    for (r = 0; r < radial_bins; ++r) {
        for (a = 0; a < angle_bins; a += 4) {
            double block_sum = 0.0;
            int width = angle_bins - a;
            int t;

            if (width > 4) {
                width = 4;
            }

            for (t = 0; t < width; ++t) {
                block_sum += smoothed_hist[r * angle_bins + (a + t)];
            }

            if (block_sum > 0.0) {
                for (t = 0; t < width; ++t) {
                    int idx = r * angle_bins + (a + t);
                    smoothed_hist[idx] /= block_sum;
                }
            }
        }
    }
}
