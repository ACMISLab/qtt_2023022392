/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2127
 * Dataset record id: teacher::codenet_4cd7365981752baa_variant_b::grounded_direct_v1
 * sample_id: codenet_4cd7365981752baa_variant_b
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
void pivoted_block_gauss_elimination(int n, double A[n][n], double b[n]) {
    for (int i = 0; i < n; ++i) {
        int pivot = i;
        double best = A[i][i] >= 0.0 ? A[i][i] : -A[i][i];

        for (int r = i + 1; r < n; ++r) {
            double v = A[r][i];
            v = v >= 0.0 ? v : -v;
            if (v > best) {
                best = v;
                pivot = r;
            }
        }

        if (pivot != i) {
            for (int c = i; c < n; ++c) {
                double tmp = A[i][c];
                A[i][c] = A[pivot][c];
                A[pivot][c] = tmp;
            }
            double tb = b[i];
            b[i] = b[pivot];
            b[pivot] = tb;
        }

        double diag = A[i][i];
        if (diag > -1e-12 && diag < 1e-12) {
            continue;
        }

        for (int r = i + 1; r < n; ++r) {
            double factor = A[r][i] / diag;
            A[r][i] = 0.0;

            int c = i + 1;
            for (; c + 3 < n; c += 4) {
                A[r][c] -= factor * A[i][c];
                A[r][c + 1] -= factor * A[i][c + 1];
                A[r][c + 2] -= factor * A[i][c + 2];
                A[r][c + 3] -= factor * A[i][c + 3];
            }
            for (; c < n; ++c) {
                A[r][c] -= factor * A[i][c];
            }

            b[r] -= factor * b[i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pivoted_block_gauss_elimination(int n, double A[n][n], double b[n]) {
    for (int i = 0; i < n; ++i) {
        int pivot = i;
        double best = A[i][i] >= 0.0 ? A[i][i] : -A[i][i];

        for (int r = i + 1; r < n; ++r) {
            double v = A[r][i];
            v = v >= 0.0 ? v : -v;
            if (v > best) {
                best = v;
                pivot = r;
            }
        }

        if (pivot != i) {
            double *Ai = A[i];
            double *Ap = A[pivot];
            int c = i;
            while (c < n) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(n - c));
                vfloat64m2_t vi = __riscv_vle64_v_f64m2(Ai + c, vl);
                vfloat64m2_t vp = __riscv_vle64_v_f64m2(Ap + c, vl);
                __riscv_vse64_v_f64m2(Ai + c, vp, vl);
                __riscv_vse64_v_f64m2(Ap + c, vi, vl);
                c += (int)vl;
            }

            double tb = b[i];
            b[i] = b[pivot];
            b[pivot] = tb;
        }

        double diag = A[i][i];
        if (diag > -1e-12 && diag < 1e-12) {
            continue;
        }

        double *Ai = A[i];
        double bi = b[i];
        for (int r = i + 1; r < n; ++r) {
            double *Ar = A[r];
            double factor = Ar[i] / diag;
            Ar[i] = 0.0;
            double neg_factor = -factor;

            int c = i + 1;
            while (c < n) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(n - c));
                vfloat64m2_t vr = __riscv_vle64_v_f64m2(Ar + c, vl);
                vfloat64m2_t vi = __riscv_vle64_v_f64m2(Ai + c, vl);
                vr = __riscv_vfmacc_vf_f64m2(vr, neg_factor, vi, vl);
                __riscv_vse64_v_f64m2(Ar + c, vr, vl);
                c += (int)vl;
            }

            b[r] -= factor * bi;
        }
    }
}
