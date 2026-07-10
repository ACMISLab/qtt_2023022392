/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0565
 * Dataset record id: teacher::codenet_242140e15ce79223_variant_b::grounded_direct_v1
 * sample_id: codenet_242140e15ce79223_variant_b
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
void build_weighted_normal_equations(
    int m,
    int n,
    const double X[m][n],
    const double y[m],
    const double w[m],
    double G[n][n],
    double h[n]
) {
    for (int i = 0; i < n; ++i) {
        h[i] = 0.0;
        for (int j = 0; j < n; ++j) {
            G[i][j] = 0.0;
        }
    }

    const int block = 8;
    for (int r0 = 0; r0 < m; r0 += block) {
        int r_end = r0 + block;
        if (r_end > m) {
            r_end = m;
        }

        for (int r = r0; r < r_end; ++r) {
            double wr = w[r];
            double yr = y[r];

            for (int c1 = 0; c1 < n; ++c1) {
                double v1 = X[r][c1];
                double wv1 = wr * v1;
                h[c1] += wv1 * yr;

                for (int c2 = c1; c2 < n; ++c2) {
                    G[c1][c2] += wv1 * X[r][c2];
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            G[j][i] = G[i][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_weighted_normal_equations(int m, int n, const double X[m][n], const double y[m], const double w[m], double G[n][n], double h[n])
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
        __riscv_vse64_v_f64m1(h + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        double *g_row = G[i];
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
            __riscv_vse64_v_f64m1(g_row + j, vz, vl);
            j += (int)vl;
        }
    }

    const int block = 8;
    for (int r0 = 0; r0 < m; r0 += block) {
        int r_end = r0 + block;
        if (r_end > m) {
            r_end = m;
        }

        for (int r = r0; r < r_end; ++r) {
            const double wr = w[r];
            const double yr = y[r];
            const double wyr = wr * yr;
            const double *x_row = X[r];

            for (int c1 = 0; c1 < n; ++c1) {
                const double v1 = x_row[c1];
                const double wv1 = wr * v1;
                h[c1] += v1 * wyr;

                for (int c2 = c1; c2 < n; ) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c2));
                    vfloat64m1_t vx2 = __riscv_vle64_v_f64m1(x_row + c2, vl);
                    vfloat64m1_t vg = __riscv_vle64_v_f64m1(G[c1] + c2, vl);
                    vg = __riscv_vfmacc_vf_f64m1(vg, wv1, vx2, vl);
                    __riscv_vse64_v_f64m1(G[c1] + c2, vg, vl);

                    c2 += (int)vl;
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            G[j][i] = G[i][j];
        }
    }
}
