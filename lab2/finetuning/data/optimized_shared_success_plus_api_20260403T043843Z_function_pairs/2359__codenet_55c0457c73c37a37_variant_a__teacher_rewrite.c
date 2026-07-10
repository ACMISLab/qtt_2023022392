/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2359
 * Dataset record id: teacher::codenet_55c0457c73c37a37_variant_a::grounded_direct_v1
 * sample_id: codenet_55c0457c73c37a37_variant_a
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
int eliminate_augmented_system(double *aug, int n, int rhs_count, double eps)
{
    int cols = n + rhs_count;
    for (int pivot = 0; pivot < n; ++pivot) {
        int best_row = pivot;
        double best_abs = aug[pivot * cols + pivot];
        if (best_abs < 0.0) {
            best_abs = -best_abs;
        }

        for (int r = pivot + 1; r < n; ++r) {
            double candidate = aug[r * cols + pivot];
            if (candidate < 0.0) {
                candidate = -candidate;
            }
            if (candidate > best_abs) {
                best_abs = candidate;
                best_row = r;
            }
        }

        if (best_abs < eps) {
            return -1;
        }

        if (best_row != pivot) {
            int row_a = pivot * cols;
            int row_b = best_row * cols;
            for (int c = pivot; c < cols; ++c) {
                double tmp = aug[row_a + c];
                aug[row_a + c] = aug[row_b + c];
                aug[row_b + c] = tmp;
            }
        }

        int pivot_base = pivot * cols;
        double pivot_val = aug[pivot_base + pivot];
        for (int c = pivot; c < cols; ++c) {
            aug[pivot_base + c] /= pivot_val;
        }

        for (int r = pivot + 1; r < n; ++r) {
            int row_base = r * cols;
            double factor = aug[row_base + pivot];
            if (factor == 0.0) {
                continue;
            }
            aug[row_base + pivot] = 0.0;
            for (int c = pivot + 1; c < cols; ++c) {
                aug[row_base + c] -= factor * aug[pivot_base + c];
            }
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int eliminate_augmented_system(double *aug, int n, int rhs_count, double eps)
{
    int cols = n + rhs_count;
    for (int pivot = 0; pivot < n; ++pivot) {
        int best_row = pivot;
        double best_abs = aug[pivot * cols + pivot];
        if (best_abs < 0.0) best_abs = -best_abs;

        for (int r = pivot + 1; r < n; ++r) {
            double candidate = aug[r * cols + pivot];
            if (candidate < 0.0) candidate = -candidate;
            if (candidate > best_abs) {
                best_abs = candidate;
                best_row = r;
            }
        }

        if (best_abs < eps) {
            return -1;
        }

        if (best_row != pivot) {
            int row_a = pivot * cols;
            int row_b = best_row * cols;
            int start = pivot;
            int remaining = cols - start;
            int off = 0;
            while (off < remaining) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(remaining - off));
                vfloat64m1_t va = __riscv_vle64_v_f64m1(aug + row_a + start + off, vl);
                vfloat64m1_t vb = __riscv_vle64_v_f64m1(aug + row_b + start + off, vl);
                __riscv_vse64_v_f64m1(aug + row_a + start + off, vb, vl);
                __riscv_vse64_v_f64m1(aug + row_b + start + off, va, vl);
                off += (int)vl;
            }
        }

        int pivot_base = pivot * cols;
        double pivot_val = aug[pivot_base + pivot];
        {
            int start = pivot;
            int remaining = cols - start;
            int off = 0;
            while (off < remaining) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(remaining - off));
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(aug + pivot_base + start + off, vl);
                vp = __riscv_vfdiv_vf_f64m1(vp, pivot_val, vl);
                __riscv_vse64_v_f64m1(aug + pivot_base + start + off, vp, vl);
                off += (int)vl;
            }
        }

        for (int r = pivot + 1; r < n; ++r) {
            int row_base = r * cols;
            double factor = aug[row_base + pivot];
            if (factor == 0.0) {
                continue;
            }

            aug[row_base + pivot] = 0.0;

            int start = pivot + 1;
            int remaining = cols - start;
            int off = 0;
            while (off < remaining) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(remaining - off));
                vfloat64m1_t vr = __riscv_vle64_v_f64m1(aug + row_base + start + off, vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(aug + pivot_base + start + off, vl);
                vr = __riscv_vfmacc_vf_f64m1(vr, -factor, vp, vl);
                __riscv_vse64_v_f64m1(aug + row_base + start + off, vr, vl);
                off += (int)vl;
            }
        }
    }

    return 0;
}
