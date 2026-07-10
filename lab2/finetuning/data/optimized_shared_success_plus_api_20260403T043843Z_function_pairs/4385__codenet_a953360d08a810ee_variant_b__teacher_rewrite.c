/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4385
 * Dataset record id: teacher::codenet_a953360d08a810ee_variant_b::grounded_direct_v1
 * sample_id: codenet_a953360d08a810ee_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
double integrate_neighbor_averaged_surface(const double *grid, int rows, int cols, int radius, double dx, double dy) {
    if (grid == 0 || rows <= 0 || cols <= 0 || radius < 0 || dx <= 0.0 || dy <= 0.0) {
        return 0.0;
    }

    double total = 0.0;

    for (int r = 0; r < rows; ++r) {
        double row_acc = 0.0;

        for (int c = 0; c < cols; ++c) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            double neighborhood_sum = 0.0;
            int count = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const double *row_ptr = grid + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    neighborhood_sum += row_ptr[cc];
                    ++count;
                }
            }

            double smoothed = neighborhood_sum / (double)count;
            double wx = (c == 0 || c == cols - 1) ? 0.5 : 1.0;
            row_acc += wx * smoothed;
        }

        double wy = (r == 0 || r == rows - 1) ? 0.5 : 1.0;
        total += wy * row_acc;
    }

    return total * dx * dy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double integrate_neighbor_averaged_surface(const double *grid, int rows, int cols, int radius, double dx, double dy)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || radius < 0 || dx <= 0.0 || dy <= 0.0) {
        return 0.0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    double total = 0.0;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        double row_acc = 0.0;
        double wy = (r == 0 || r == rows - 1) ? 0.5 : 1.0;

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            const int width = c1 - c0 + 1;
            const int height = r1 - r0 + 1;
            const double inv_count = 1.0 / (double)(width * height);

            double neighborhood_sum = 0.0;

            for (int rr = r0; rr <= r1; ++rr) {
                const double *ptr = grid + (size_t)rr * (size_t)cols + (size_t)c0;
                size_t rem = (size_t)width;
                vfloat64m1_t vacc = vzero;

                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e64m1(rem);
                    vfloat64m1_t v = __riscv_vle64_v_f64m1(ptr, vl);
                    vacc = __riscv_vfadd_vv_f64m1(vacc, v, vl);
                    ptr += vl;
                    rem -= vl;
                }

                vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
                neighborhood_sum += __riscv_vfmv_f_s_f64m1_f64(red);
            }

            double smoothed = neighborhood_sum * inv_count;
            double wx = (c == 0 || c == cols - 1) ? 0.5 : 1.0;
            row_acc += wx * smoothed;
        }

        total += wy * row_acc;
    }

    return total * dx * dy;
}
