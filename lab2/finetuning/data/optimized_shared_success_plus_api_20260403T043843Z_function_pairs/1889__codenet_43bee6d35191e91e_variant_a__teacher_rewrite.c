/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1889
 * Dataset record id: teacher::codenet_43bee6d35191e91e_variant_a::grounded_direct_v1
 * sample_id: codenet_43bee6d35191e91e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int selective_row_elimination(double *mat, int n, int ld, double pivot_eps, double drop_ratio) {
    int applied = 0;
    if (!mat || n <= 0 || ld <= 0) return 0;

    for (int i = 0; i < n && i < ld; ++i) {
        int pivot_row = i * ld;
        double pivot = mat[pivot_row + i];
        if (pivot > -pivot_eps && pivot < pivot_eps) {
            continue;
        }

        double inv_pivot = 1.0 / pivot;
        double tail_l1 = 0.0;
        for (int c = i + 1; c < ld; ++c) {
            double normalized = mat[pivot_row + c] * inv_pivot;
            mat[pivot_row + c] = normalized;
            tail_l1 += (normalized < 0.0) ? -normalized : normalized;
        }
        mat[pivot_row + i] = 1.0;

        int tail_count = ld - (i + 1);
        double drop_threshold = (tail_count > 0) ? (tail_l1 / (double)tail_count) * drop_ratio : 0.0;

        for (int r = 0; r < n; ++r) {
            if (r == i) continue;
            int row = r * ld;
            double factor = mat[row + i];
            double abs_factor = (factor < 0.0) ? -factor : factor;
            if (abs_factor <= drop_threshold) {
                mat[row + i] = 0.0;
                continue;
            }
            for (int c = i + 1; c < ld; ++c) {
                mat[row + c] -= factor * mat[pivot_row + c];
            }
            mat[row + i] = 0.0;
            ++applied;
        }
    }

    return applied;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int selective_row_elimination(double *mat, int n, int ld, double pivot_eps, double drop_ratio)
{
    int applied = 0;
    if (!mat || n <= 0 || ld <= 0) return 0;

    const size_t vlmax = __riscv_vsetvlmax_e64m1();

    for (int i = 0; i < n && i < ld; ++i) {
        int pivot_row = i * ld;
        double pivot = mat[pivot_row + i];
        if (pivot > -pivot_eps && pivot < pivot_eps) {
            continue;
        }

        double inv_pivot = 1.0 / pivot;
        double tail_l1 = 0.0;

        int c = i + 1;
        int remaining = ld - c;

        if (remaining > 0) {
            vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            int c_vec = c;

            for (; remaining >= (int)vlmax; remaining -= (int)vlmax, c_vec += (int)vlmax) {
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(mat + pivot_row + c_vec, vlmax);
                vp = __riscv_vfmul_vf_f64m1(vp, inv_pivot, vlmax);
                __riscv_vse64_v_f64m1(mat + pivot_row + c_vec, vp, vlmax);
                vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vp, vlmax);
                vsum = __riscv_vfadd_vv_f64m1(vsum, vabs, vlmax);
            }

            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
            tail_l1 = __riscv_vfmv_f_s_f64m1_f64(vred);

            for (int cc = c_vec; cc < ld; ++cc) {
                double normalized = mat[pivot_row + cc] * inv_pivot;
                mat[pivot_row + cc] = normalized;
                tail_l1 += (normalized < 0.0) ? -normalized : normalized;
            }
        }

        mat[pivot_row + i] = 1.0;

        int tail_count = ld - (i + 1);
        double drop_threshold = (tail_count > 0) ? (tail_l1 / (double)tail_count) * drop_ratio : 0.0;

        for (int r = 0; r < n; ++r) {
            if (r == i) continue;

            int row = r * ld;
            double factor = mat[row + i];
            double abs_factor = (factor < 0.0) ? -factor : factor;
            if (abs_factor <= drop_threshold) {
                mat[row + i] = 0.0;
                continue;
            }

            const double neg_factor = -factor;
            for (int cc = i + 1; cc < ld; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(ld - cc));
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(mat + pivot_row + cc, vl);
                vfloat64m1_t vr = __riscv_vle64_v_f64m1(mat + row + cc, vl);
                vr = __riscv_vfmacc_vf_f64m1(vr, neg_factor, vp, vl);
                __riscv_vse64_v_f64m1(mat + row + cc, vr, vl);
                cc += (int)vl;
            }

            mat[row + i] = 0.0;
            ++applied;
        }
    }

    return applied;
}
