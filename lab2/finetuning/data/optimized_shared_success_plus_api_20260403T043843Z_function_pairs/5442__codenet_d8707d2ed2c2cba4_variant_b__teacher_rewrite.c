/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5442
 * Dataset record id: teacher::codenet_d8707d2ed2c2cba4_variant_b::grounded_direct_v1
 * sample_id: codenet_d8707d2ed2c2cba4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int count_neighborhood_sum_hits(const int *grid, int rows, int cols, int radius, int target_sum) {
    if (grid == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int hits = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;

            for (int rr = r0; rr <= r1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += grid[base + cc];
                }
            }

            if (acc == target_sum) {
                hits += 1;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_sum_hits(const int *grid, int rows, int cols, int radius, int target_sum)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int hits = 0;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }

            int acc = 0;
            int width = c1 - c0 + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);

            for (int rr = r0; rr <= r1; ++rr) {
                const int *ptr = grid + rr * cols + c0;
                int remaining = width;
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(ptr, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                    ptr += (int)vl;
                    remaining -= (int)vl;
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
                int partial = 0;
                __riscv_vse32_v_i32m1(&partial, vred, 1);
                acc += partial;
            }

            if (acc == target_sum) {
                hits += 1;
            }
        }
    }

    return hits;
}
