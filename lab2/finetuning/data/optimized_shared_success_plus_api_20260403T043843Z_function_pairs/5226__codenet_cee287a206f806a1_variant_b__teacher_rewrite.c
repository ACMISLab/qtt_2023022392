/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5226
 * Dataset record id: teacher::codenet_cee287a206f806a1_variant_b::grounded_direct_v1
 * sample_id: codenet_cee287a206f806a1_variant_b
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
int scatter_and_accumulate(const int *grid, int rows, int cols, int *scatter, int *window_sum)
{
    if (!grid || !scatter || !window_sum || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        scatter[i] = 0;
        window_sum[i] = 0;
    }

    int active = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = grid[r * cols + c];
            if (v <= 0) {
                continue;
            }
            ++active;

            int step_r = (v % 4) + 1;
            int step_c = ((v / 2) % 4) + 1;
            int block_h = (v % 2) + 1;
            int block_w = ((v / 3) % 2) + 1;

            for (int rr = r; rr < rows; rr += step_r) {
                for (int cc = c; cc < cols; cc += step_c) {
                    for (int br = 0; br < block_h && rr + br < rows; ++br) {
                        int base = (rr + br) * cols;
                        for (int bc = 0; bc < block_w && cc + bc < cols; ++bc) {
                            scatter[base + cc + bc] += v;
                        }
                    }
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += scatter[base + cc];
                }
            }
            window_sum[r * cols + c] = sum;
        }
    }

    return active;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scatter_and_accumulate(const int *grid, int rows, int cols, int *scatter, int *window_sum)
{
    if (!grid || !scatter || !window_sum || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(scatter + i, vzero, vl);
        __riscv_vse32_v_i32m8(window_sum + i, vzero, vl);
        i += (int)vl;
    }

    int active = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = grid[r * cols + c];
            if (v <= 0) {
                continue;
            }
            ++active;

            int step_r = (v % 4) + 1;
            int step_c = ((v / 2) % 4) + 1;
            int block_h = (v % 2) + 1;
            int block_w = ((v / 3) % 2) + 1;

            for (int rr = r; rr < rows; rr += step_r) {
                for (int cc = c; cc < cols; cc += step_c) {
                    for (int br = 0; br < block_h && rr + br < rows; ++br) {
                        int base = (rr + br) * cols + cc;
                        for (int bc = 0; bc < block_w && cc + bc < cols; ++bc) {
                            scatter[base + bc] += v;
                        }
                    }
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int out_base = r * cols;

        if (cols == 1) {
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                sum += scatter[rr * cols];
            }
            window_sum[out_base] = sum;
            continue;
        }

        int left_sum = 0;
        for (int rr = r0; rr <= r1; ++rr) {
            int base = rr * cols;
            left_sum += scatter[base];
            left_sum += scatter[base + 1];
        }
        window_sum[out_base] = left_sum;

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols + c - 1;
                vint32m1_t v0 = __riscv_vle32_v_i32m1(scatter + base, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(scatter + base + 1, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(scatter + base + 2, vl);
                vint32m1_t vrow = __riscv_vadd_vv_i32m1(v0, v1, vl);
                vrow = __riscv_vadd_vv_i32m1(vrow, v2, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
            }

            __riscv_vse32_v_i32m1(window_sum + out_base + c, vsum, vl);
            c += (int)vl;
        }

        int right_sum = 0;
        for (int rr = r0; rr <= r1; ++rr) {
            int base = rr * cols + cols - 2;
            right_sum += scatter[base];
            right_sum += scatter[base + 1];
        }
        window_sum[out_base + cols - 1] = right_sum;
    }

    return active;
}
