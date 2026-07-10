/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4332
 * Dataset record id: teacher::codenet_a5d435ac20c0dec6_variant_b::grounded_direct_v1
 * sample_id: codenet_a5d435ac20c0dec6_variant_b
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
void build_blocked_augmented_system(int n, const double A[n][n], const double b[n], double B[n][n + 1]) {
    const int block = 8;

    for (int i = 0; i < n; ++i) {
        B[i][n] = b[i];
        for (int j = 0; j < n; ++j) {
            B[i][j] = 0.0;
        }
    }

    for (int ii = 0; ii < n; ii += block) {
        int i_end = ii + block;
        if (i_end > n) i_end = n;

        for (int jj = 0; jj < n; jj += block) {
            int j_end = jj + block;
            if (j_end > n) j_end = n;

            for (int i = ii; i < i_end; ++i) {
                for (int j = jj; j < j_end; ++j) {
                    double c = A[i][j];
                    double u = (i > 0) ? A[i - 1][j] : c;
                    double d = (i + 1 < n) ? A[i + 1][j] : c;
                    double l = (j > 0) ? A[i][j - 1] : c;
                    double r = (j + 1 < n) ? A[i][j + 1] : c;
                    B[i][j] = 0.4 * c + 0.15 * (u + d + l + r);
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        double avg = 0.0;
        for (int j = 0; j < n; ++j) {
            avg += B[i][j];
        }
        B[i][n] -= avg / (double)n;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_blocked_augmented_system(int n, const double A[n][n], const double b[n], double B[n][n + 1])
{
    const int block = 8;

    for (int i = 0; i < n; ++i) {
        B[i][n] = b[i];
    }

    for (int ii = 0; ii < n; ii += block) {
        int i_end = ii + block;
        if (i_end > n) i_end = n;

        for (int jj = 0; jj < n; jj += block) {
            int j_end = jj + block;
            if (j_end > n) j_end = n;

            for (int i = ii; i < i_end; ++i) {
                const double *row_u = (i > 0) ? A[i - 1] : A[i];
                const double *row_c = A[i];
                const double *row_d = (i + 1 < n) ? A[i + 1] : A[i];

                int jv_start = jj < 1 ? 1 : jj;
                int jv_end = j_end > (n - 1) ? (n - 1) : j_end;

                for (int j = jj; j < jv_start; ++j) {
                    double c = row_c[j];
                    double u = row_u[j];
                    double d = row_d[j];
                    double l = (j > 0) ? row_c[j - 1] : c;
                    double r = (j + 1 < n) ? row_c[j + 1] : c;
                    B[i][j] = 0.4 * c + 0.15 * (u + d + l + r);
                }

                int j = jv_start;
                while (j < jv_end) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(jv_end - j));

                    vfloat64m1_t vc = __riscv_vle64_v_f64m1(row_c + j, vl);
                    vfloat64m1_t vu = __riscv_vle64_v_f64m1(row_u + j, vl);
                    vfloat64m1_t vd = __riscv_vle64_v_f64m1(row_d + j, vl);
                    vfloat64m1_t vlft = __riscv_vle64_v_f64m1(row_c + j - 1, vl);
                    vfloat64m1_t vrgt = __riscv_vle64_v_f64m1(row_c + j + 1, vl);

                    vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(vu, vd, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, vlft, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, vrgt, vl);

                    vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vc, 0.4, vl);
                    vout = __riscv_vfmacc_vf_f64m1(vout, 0.15, vsum, vl);

                    __riscv_vse64_v_f64m1(&B[i][j], vout, vl);
                    j += (int)vl;
                }

                for (int jt = jv_end; jt < j_end; ++jt) {
                    double c = row_c[jt];
                    double u = row_u[jt];
                    double d = row_d[jt];
                    double l = (jt > 0) ? row_c[jt - 1] : c;
                    double r = (jt + 1 < n) ? row_c[jt + 1] : c;
                    B[i][jt] = 0.4 * c + 0.15 * (u + d + l + r);
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        double sum_tail = 0.0;
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int j = 0;
        for (; j + (int)vlmax <= n; j += (int)vlmax) {
            size_t vl = vlmax;
            vfloat64m1_t vv = __riscv_vle64_v_f64m1(&B[i][j], vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vv, vl);
        }
        for (; j < n; ++j) {
            sum_tail += B[i][j];
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        double sum_vec = 0.0;
        __riscv_vse64_v_f64m1(&sum_vec, vred, 1);

        B[i][n] -= (sum_vec + sum_tail) / (double)n;
    }
}
