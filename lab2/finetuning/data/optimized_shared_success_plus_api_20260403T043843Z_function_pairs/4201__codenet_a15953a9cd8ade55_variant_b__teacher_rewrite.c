/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4201
 * Dataset record id: teacher::codenet_a15953a9cd8ade55_variant_b::grounded_direct_v1
 * sample_id: codenet_a15953a9cd8ade55_variant_b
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
void assemble_smoothed_augmented_system(
    int n,
    const double A[n][n],
    const double b[n],
    double B[n][n + 1])
{
    for (int i = 0; i < n; ++i) {
        double row_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            double center = A[i][j];
            double up = (i > 0) ? A[i - 1][j] : center;
            double down = (i + 1 < n) ? A[i + 1][j] : center;
            double left = (j > 0) ? A[i][j - 1] : center;
            double right = (j + 1 < n) ? A[i][j + 1] : center;

            double smoothed = 0.4 * center + 0.15 * (up + down + left + right);
            B[i][j] = smoothed;
            row_sum += smoothed;
        }
        B[i][n] = b[i] - 0.1 * row_sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void assemble_smoothed_augmented_system(int n, const double A[n][n], const double b[n], double B[n][n + 1])
{
    if (n <= 0) return;

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    for (int i = 0; i < n; ++i) {
        const double *row = A[i];
        const double *up_row = (i > 0) ? A[i - 1] : row;
        const double *down_row = (i + 1 < n) ? A[i + 1] : row;
        double *out = B[i];

        double row_sum = 0.0;

        {
            const double center = row[0];
            const double up = up_row[0];
            const double down = down_row[0];
            const double left = center;
            const double right = (n > 1) ? row[1] : center;
            const double smoothed = 0.4 * center + 0.15 * (up + down + left + right);
            out[0] = smoothed;
            row_sum += smoothed;
        }

        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int j = 1;
        const int interior_end = n - 1;
        while (j < interior_end) {
            const size_t vl = __riscv_vsetvl_e64m1((size_t)(interior_end - j));

            const vfloat64m1_t vcenter = __riscv_vle64_v_f64m1(row + j, vl);
            const vfloat64m1_t vup = __riscv_vle64_v_f64m1(up_row + j, vl);
            const vfloat64m1_t vdown = __riscv_vle64_v_f64m1(down_row + j, vl);
            const vfloat64m1_t vleft = __riscv_vle64_v_f64m1(row + j - 1, vl);
            const vfloat64m1_t vright = __riscv_vle64_v_f64m1(row + j + 1, vl);

            vfloat64m1_t vneigh = __riscv_vfadd_vv_f64m1(vup, vdown, vl);
            vneigh = __riscv_vfadd_vv_f64m1(vneigh, vleft, vl);
            vneigh = __riscv_vfadd_vv_f64m1(vneigh, vright, vl);

            vfloat64m1_t vsmoothed = __riscv_vfmul_vf_f64m1(vcenter, 0.4, vl);
            vneigh = __riscv_vfmul_vf_f64m1(vneigh, 0.15, vl);
            vsmoothed = __riscv_vfadd_vv_f64m1(vsmoothed, vneigh, vl);

            __riscv_vse64_v_f64m1(out + j, vsmoothed, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vsmoothed, vl);

            j += (int)vl;
        }

        if (n > 2) {
            const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            const vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vsum, vzero, vlmax);
            double vec_sum = 0.0;
            __riscv_vse64_v_f64m1(&vec_sum, vred, 1);
            row_sum += vec_sum;
        }

        if (n > 1) {
            const int last = n - 1;
            const double center = row[last];
            const double up = up_row[last];
            const double down = down_row[last];
            const double left = row[last - 1];
            const double right = center;
            const double smoothed = 0.4 * center + 0.15 * (up + down + left + right);
            out[last] = smoothed;
            row_sum += smoothed;
        }

        out[n] = b[i] - 0.1 * row_sum;
    }
}
