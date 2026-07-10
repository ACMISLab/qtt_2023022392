/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2802
 * Dataset record id: teacher::codenet_670a61f11fd8f719_variant_b::grounded_direct_v1
 * sample_id: codenet_670a61f11fd8f719_variant_b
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
void neighborhood_prefix_counts(const int *matrix, int rows, int cols, int radius, int threshold, int *prefix_counts)
{
    if (matrix == 0 || prefix_counts == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int r0 = i - radius;
        int r1 = i + radius;
        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }

        for (int j = 0; j < cols; ++j) {
            int c0 = j - radius;
            int c1 = j + radius;
            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }

            int local_count = 0;
            for (int r = r0; r <= r1; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = c0; c <= c1; ++c) {
                    if (row_ptr[c] > threshold) {
                        local_count++;
                    }
                }
            }

            prefix_counts[i * cols + j] = local_count;
        }
    }

    int running = 0;
    for (int i = 0; i < rows; ++i) {
        int base = i * cols;
        for (int j = 0; j < cols; ++j) {
            int idx = base + j;
            running += prefix_counts[idx];
            prefix_counts[idx] = running;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_prefix_counts(const int *matrix, int rows, int cols, int radius, int threshold, int *prefix_counts)
{
    if (matrix == 0 || prefix_counts == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);

    for (int i = 0; i < rows; ++i) {
        int r0 = i - radius;
        int r1 = i + radius;
        if (r0 < 0) {
            r0 = 0;
        }
        if (r1 >= rows) {
            r1 = rows - 1;
        }

        for (int j = 0; j < cols; ++j) {
            int c0 = j - radius;
            int c1 = j + radius;
            if (c0 < 0) {
                c0 = 0;
            }
            if (c1 >= cols) {
                c1 = cols - 1;
            }

            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int r = r0; r <= r1; ++r) {
                const int *row_ptr = matrix + r * cols;
                int c = c0;
                while (c <= c1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c + 1));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                    vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, threshold, vl);
                    vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vl);
                    c += (int)vl;
                }
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int local_count = __riscv_vmv_x_s_i32m1_i32(vsum);
            prefix_counts[i * cols + j] = local_count;
        }
    }

    int running = 0;
    for (int i = 0; i < rows; ++i) {
        int base = i * cols;
        for (int j = 0; j < cols; ++j) {
            int idx = base + j;
            running += prefix_counts[idx];
            prefix_counts[idx] = running;
        }
    }
}
