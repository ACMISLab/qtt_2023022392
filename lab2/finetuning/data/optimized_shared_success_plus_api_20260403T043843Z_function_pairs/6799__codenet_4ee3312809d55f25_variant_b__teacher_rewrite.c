/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6799
 * Dataset record id: teacher::codenet_4ee3312809d55f25_variant_b::grounded_direct_v1
 * sample_id: codenet_4ee3312809d55f25_variant_b
 * split: val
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
double blocked_stencil_blend(int rows, int cols, const double a[rows][cols], const double b[rows][cols], double out[rows][cols]) {
    const int block = 4;
    double total = 0.0;

    for (int bi = 0; bi < rows; bi += block) {
        int i_end = bi + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block) {
            int j_end = bj + block;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    double center = 0.6 * a[i][j] + 0.4 * b[i][j];
                    double neighbor_sum = 0.0;
                    int neighbor_count = 0;

                    if (i > 0) {
                        neighbor_sum += a[i - 1][j];
                        ++neighbor_count;
                    }
                    if (i + 1 < rows) {
                        neighbor_sum += a[i + 1][j];
                        ++neighbor_count;
                    }
                    if (j > 0) {
                        neighbor_sum += b[i][j - 1];
                        ++neighbor_count;
                    }
                    if (j + 1 < cols) {
                        neighbor_sum += b[i][j + 1];
                        ++neighbor_count;
                    }

                    double value = center;
                    if (neighbor_count > 0) {
                        value += 0.2 * (neighbor_sum / (double)neighbor_count);
                    }

                    out[i][j] = value;
                    total += value;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double blocked_stencil_blend(int rows, int cols, const double a[rows][cols], const double b[rows][cols], double out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0.0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    double total = 0.0;

    if (rows > 2 && cols > 2) {
        for (int i = 1; i + 1 < rows; ++i) {
            int j = 1;
            const int j_end = cols - 1;
            while (j < j_end) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(j_end - j));

                const double *ap = &a[i][j];
                const double *bp = &b[i][j];
                const double *aup = &a[i - 1][j];
                const double *adn = &a[i + 1][j];
                const double *bpl = &b[i][j - 1];
                const double *bpr = &b[i][j + 1];

                vfloat64m1_t va = __riscv_vle64_v_f64m1(ap, vl);
                vfloat64m1_t vb = __riscv_vle64_v_f64m1(bp, vl);
                vfloat64m1_t vau = __riscv_vle64_v_f64m1(aup, vl);
                vfloat64m1_t vad = __riscv_vle64_v_f64m1(adn, vl);
                vfloat64m1_t vbl = __riscv_vle64_v_f64m1(bpl, vl);
                vfloat64m1_t vbr = __riscv_vle64_v_f64m1(bpr, vl);

                vfloat64m1_t vcenter = __riscv_vfmul_vf_f64m1(va, 0.6, vl);
                vcenter = __riscv_vfmacc_vf_f64m1(vcenter, 0.4, vb, vl);

                vfloat64m1_t vns = __riscv_vfadd_vv_f64m1(vau, vad, vl);
                vfloat64m1_t vns2 = __riscv_vfadd_vv_f64m1(vbl, vbr, vl);
                vns = __riscv_vfadd_vv_f64m1(vns, vns2, vl);

                vfloat64m1_t vvalue = __riscv_vfmacc_vf_f64m1(vcenter, 0.05, vns, vl);

                __riscv_vse64_v_f64m1(&out[i][j], vvalue, vl);
                vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, vvalue, vl);

                j += (int)vl;
            }
        }
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if (i > 0 && (i + 1) < rows && j > 0 && (j + 1) < cols) {
                continue;
            }

            double center = 0.6 * a[i][j] + 0.4 * b[i][j];
            double neighbor_sum = 0.0;
            int neighbor_count = 0;

            if (i > 0) {
                neighbor_sum += a[i - 1][j];
                ++neighbor_count;
            }
            if (i + 1 < rows) {
                neighbor_sum += a[i + 1][j];
                ++neighbor_count;
            }
            if (j > 0) {
                neighbor_sum += b[i][j - 1];
                ++neighbor_count;
            }
            if (j + 1 < cols) {
                neighbor_sum += b[i][j + 1];
                ++neighbor_count;
            }

            double value = center;
            if (neighbor_count > 0) {
                value += 0.2 * (neighbor_sum / (double)neighbor_count);
            }

            out[i][j] = value;
            total += value;
        }
    }

    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vinit, vlmax);
    total += __riscv_vfmv_f_s_f64m1_f64(vred);
    return total;
}
