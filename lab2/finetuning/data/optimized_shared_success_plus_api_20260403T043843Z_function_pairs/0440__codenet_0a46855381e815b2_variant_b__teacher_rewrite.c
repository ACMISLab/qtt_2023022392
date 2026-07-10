/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0440
 * Dataset record id: teacher::codenet_0a46855381e815b2_variant_b::grounded_direct_v1
 * sample_id: codenet_0a46855381e815b2_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int accumulate_parenthesis_neighborhood(const char *grid, int rows, int cols, int radius, int *heat, int *stack_buf) {
    if (!grid || !heat || !stack_buf || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    int idx = 0;
    int total_cells = rows * cols;
    while (idx < total_cells) {
        heat[idx] = 0;
        idx++;
    }

    int pair_count = 0;
    int r = 0;
    while (r < rows) {
        int top = 0;
        int c = 0;

        while (c < cols) {
            char token = grid[r * cols + c];

            if (token == '(') {
                if (top < cols) {
                    stack_buf[top] = c;
                    top++;
                }
            } else if (token == ')' && top > 0) {
                top--;
                int left = stack_buf[top];

                int r0 = r - radius;
                int r1 = r + radius;
                if (r0 < 0) r0 = 0;
                if (r1 >= rows) r1 = rows - 1;

                int rr = r0;
                while (rr <= r1) {
                    int c0 = left - radius;
                    int c1 = c + radius;
                    if (c0 < 0) c0 = 0;
                    if (c1 >= cols) c1 = cols - 1;

                    int cc = c0;
                    while (cc <= c1) {
                        heat[rr * cols + cc] += 1;
                        cc++;
                    }
                    rr++;
                }

                pair_count++;
            }

            c++;
        }

        r++;
    }

    return pair_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_parenthesis_neighborhood(const char *grid, int rows, int cols, int radius, int *heat, int *stack_buf)
{
    if (!grid || !heat || !stack_buf || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    int idx = 0;
    int total_cells = rows * cols;
    while (idx < total_cells) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_cells - idx));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(heat + idx, vzero, vl);
        idx += (int)vl;
    }

    int pair_count = 0;
    int r = 0;
    while (r < rows) {
        int top = 0;
        int c = 0;

        while (c < cols) {
            char token = grid[r * cols + c];

            if (token == '(') {
                if (top < cols) {
                    stack_buf[top] = c;
                    top++;
                }
            } else if (token == ')' && top > 0) {
                top--;
                int left = stack_buf[top];

                int r0 = r - radius;
                int r1 = r + radius;
                if (r0 < 0) r0 = 0;
                if (r1 >= rows) r1 = rows - 1;

                int c0 = left - radius;
                int c1 = c + radius;
                if (c0 < 0) c0 = 0;
                if (c1 >= cols) c1 = cols - 1;
                int span = c1 - c0 + 1;

                int rr = r0;
                while (rr <= r1) {
                    int *row_heat = heat + rr * cols + c0;
                    int off = 0;
                    while (off < span) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(span - off));
                        vint32m1_t vheat = __riscv_vle32_v_i32m1(row_heat + off, vl);
                        vheat = __riscv_vadd_vx_i32m1(vheat, 1, vl);
                        __riscv_vse32_v_i32m1(row_heat + off, vheat, vl);
                        off += (int)vl;
                    }
                    rr++;
                }

                pair_count++;
            }

            c++;
        }

        r++;
    }

    return pair_count;
}
