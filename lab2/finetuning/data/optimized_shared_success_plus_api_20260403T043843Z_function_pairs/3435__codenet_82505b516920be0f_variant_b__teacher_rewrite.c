/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3435
 * Dataset record id: teacher::codenet_82505b516920be0f_variant_b::grounded_direct_v1
 * sample_id: codenet_82505b516920be0f_variant_b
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
double accumulate_weighted_corner_neighbors(const float *src, float *dst, int rows, int cols, int d) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || d <= 0) {
        return 0.0;
    }

    int max_i = 0;
    if (d < 600) {
        max_i = (600 - d) / d;
    }

    double total = 0.0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double s = 0.0;
            double wsum = 0.0;

            for (int i = 1; i <= max_i; ++i) {
                int step = d * i;
                int y = step * step;
                double w = (double)d * (double)y;

                int r0 = r - step;
                int r1 = r + step;
                int c0 = c - step;
                int c1 = c + step;

                if (r0 >= 0 && c0 >= 0) {
                    s += w * (double)src[r0 * cols + c0];
                    wsum += w;
                }
                if (r0 >= 0 && c1 < cols) {
                    s += w * (double)src[r0 * cols + c1];
                    wsum += w;
                }
                if (r1 < rows && c0 >= 0) {
                    s += w * (double)src[r1 * cols + c0];
                    wsum += w;
                }
                if (r1 < rows && c1 < cols) {
                    s += w * (double)src[r1 * cols + c1];
                    wsum += w;
                }
            }

            if (wsum > 0.0) {
                dst[r * cols + c] = (float)(s / wsum);
            } else {
                dst[r * cols + c] = src[r * cols + c];
            }

            total += (double)dst[r * cols + c];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double accumulate_weighted_corner_neighbors(const float *src, float *dst, int rows, int cols, int d)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || d <= 0) {
        return 0.0;
    }

    int max_i = 0;
    if (d < 600) {
        max_i = (600 - d) / d;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vfloat64m2_t vtot = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int r = 0; r < rows; ++r) {
        double sacc[cols];
        double wacc[cols];

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat64m2_t vzero = __riscv_vfmv_v_f_f64m2(0.0, vl);
            __riscv_vse64_v_f64m2(sacc + c, vzero, vl);
            __riscv_vse64_v_f64m2(wacc + c, vzero, vl);
            c += (int)vl;
        }

        for (int i = 1; i <= max_i; ++i) {
            int step = d * i;
            int y = step * step;
            double w = (double)d * (double)y;

            int r0 = r - step;
            int r1 = r + step;

            if (r0 >= 0) {
                const float *row0 = src + r0 * cols;

                if (step < cols) {
                    int n = cols - step;

                    {
                        const float *psrc = row0;
                        double *ps = sacc + step;
                        double *pw = wacc + step;
                        int rem = n;
                        while (rem > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                            vfloat32m1_t vv = __riscv_vle32_v_f32m1(psrc, vl);
                            vfloat64m2_t vvd = __riscv_vfwcvt_f_f_v_f64m2(vv, vl);

                            vfloat64m2_t vs = __riscv_vle64_v_f64m2(ps, vl);
                            vfloat64m2_t vw = __riscv_vle64_v_f64m2(pw, vl);
                            vs = __riscv_vfadd_vv_f64m2(vs, __riscv_vfmul_vf_f64m2(vvd, w, vl), vl);
                            vw = __riscv_vfadd_vf_f64m2(vw, w, vl);
                            __riscv_vse64_v_f64m2(ps, vs, vl);
                            __riscv_vse64_v_f64m2(pw, vw, vl);
                            psrc += vl;
                            ps += vl;
                            pw += vl;
                            rem -= (int)vl;
                        }
                    }

                    {
                        const float *psrc = row0 + step;
                        double *ps = sacc;
                        double *pw = wacc;
                        int rem = n;
                        while (rem > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                            vfloat32m1_t vv = __riscv_vle32_v_f32m1(psrc, vl);
                            vfloat64m2_t vvd = __riscv_vfwcvt_f_f_v_f64m2(vv, vl);

                            vfloat64m2_t vs = __riscv_vle64_v_f64m2(ps, vl);
                            vfloat64m2_t vw = __riscv_vle64_v_f64m2(pw, vl);
                            vs = __riscv_vfadd_vv_f64m2(vs, __riscv_vfmul_vf_f64m2(vvd, w, vl), vl);
                            vw = __riscv_vfadd_vf_f64m2(vw, w, vl);
                            __riscv_vse64_v_f64m2(ps, vs, vl);
                            __riscv_vse64_v_f64m2(pw, vw, vl);
                            psrc += vl;
                            ps += vl;
                            pw += vl;
                            rem -= (int)vl;
                        }
                    }
                }
            }

            if (r1 < rows) {
                const float *row1 = src + r1 * cols;

                if (step < cols) {
                    int n = cols - step;

                    {
                        const float *psrc = row1;
                        double *ps = sacc + step;
                        double *pw = wacc + step;
                        int rem = n;
                        while (rem > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                            vfloat32m1_t vv = __riscv_vle32_v_f32m1(psrc, vl);
                            vfloat64m2_t vvd = __riscv_vfwcvt_f_f_v_f64m2(vv, vl);

                            vfloat64m2_t vs = __riscv_vle64_v_f64m2(ps, vl);
                            vfloat64m2_t vw = __riscv_vle64_v_f64m2(pw, vl);
                            vs = __riscv_vfadd_vv_f64m2(vs, __riscv_vfmul_vf_f64m2(vvd, w, vl), vl);
                            vw = __riscv_vfadd_vf_f64m2(vw, w, vl);
                            __riscv_vse64_v_f64m2(ps, vs, vl);
                            __riscv_vse64_v_f64m2(pw, vw, vl);
                            psrc += vl;
                            ps += vl;
                            pw += vl;
                            rem -= (int)vl;
                        }
                    }

                    {
                        const float *psrc = row1 + step;
                        double *ps = sacc;
                        double *pw = wacc;
                        int rem = n;
                        while (rem > 0) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                            vfloat32m1_t vv = __riscv_vle32_v_f32m1(psrc, vl);
                            vfloat64m2_t vvd = __riscv_vfwcvt_f_f_v_f64m2(vv, vl);

                            vfloat64m2_t vs = __riscv_vle64_v_f64m2(ps, vl);
                            vfloat64m2_t vw = __riscv_vle64_v_f64m2(pw, vl);
                            vs = __riscv_vfadd_vv_f64m2(vs, __riscv_vfmul_vf_f64m2(vvd, w, vl), vl);
                            vw = __riscv_vfadd_vf_f64m2(vw, w, vl);
                            __riscv_vse64_v_f64m2(ps, vs, vl);
                            __riscv_vse64_v_f64m2(pw, vw, vl);
                            psrc += vl;
                            ps += vl;
                            pw += vl;
                            rem -= (int)vl;
                        }
                    }
                }
            }
        }

        const float *src_row = src + (ptrdiff_t)r * (ptrdiff_t)cols;
        float *dst_row = dst + (ptrdiff_t)r * (ptrdiff_t)cols;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vfloat64m2_t vs = __riscv_vle64_v_f64m2(sacc + c, vl);
            vfloat64m2_t vw = __riscv_vle64_v_f64m2(wacc + c, vl);
            vbool32_t m = __riscv_vmfgt_vf_f64m2_b32(vw, 0.0, vl);

            vfloat64m2_t vone = __riscv_vfmv_v_f_f64m2(1.0, vl);
            vfloat64m2_t vw_safe = __riscv_vmerge_vvm_f64m2(vone, vw, m, vl);
            vfloat64m2_t vdiv = __riscv_vfdiv_vv_f64m2(vs, vw_safe, vl);
            vfloat32m1_t vdivf = __riscv_vfncvt_f_f_w_f32m1(vdiv, vl);

            vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src_row + c, vl);
            vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vsrc, vdivf, m, vl);
            __riscv_vse32_v_f32m1(dst_row + c, vout, vl);

            vfloat64m2_t voutd = __riscv_vfwcvt_f_f_v_f64m2(vout, vl);
            vtot = __riscv_vfadd_vv_f64m2_tu(vtot, vtot, voutd, vl);
            c += (int)vl;
        }
    }

    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vtot, vzero1, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
