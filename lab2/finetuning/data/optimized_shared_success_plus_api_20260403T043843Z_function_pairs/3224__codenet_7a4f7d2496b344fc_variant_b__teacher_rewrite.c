/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3224
 * Dataset record id: teacher::codenet_7a4f7d2496b344fc_variant_b::grounded_direct_v1
 * sample_id: codenet_7a4f7d2496b344fc_variant_b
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
int bracket_grid_block_score(
    int rows,
    int cols,
    const char grid[rows][cols],
    int pressure[rows][cols],
    int block2x2[rows][cols]
) {
    if (!grid || !pressure || !block2x2 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int total = 0;

    for (int r = 0; r < rows; ++r) {
        char stack_buf[256];
        int top = 0;
        int row_penalty = 0;

        for (int c = 0; c < cols; ++c) {
            char ch = grid[r][c];

            if (ch == '(' || ch == '{' || ch == '[') {
                if (top < (int)(sizeof(stack_buf) / sizeof(stack_buf[0]))) {
                    stack_buf[top++] = ch;
                } else {
                    row_penalty += 2;
                }
            } else if (ch == ')' || ch == '}' || ch == ']') {
                if (top == 0) {
                    row_penalty += 3;
                } else {
                    char open = stack_buf[--top];
                    if (!((open == '(' && ch == ')') ||
                          (open == '{' && ch == '}') ||
                          (open == '[' && ch == ']'))) {
                        row_penalty += 2;
                    }
                }
            }

            pressure[r][c] = row_penalty + top;
        }

        if (top > 0) {
            pressure[r][cols - 1] += top;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r + 1 < rows && c + 1 < cols) {
                int s = pressure[r][c]
                      + pressure[r][c + 1]
                      + pressure[r + 1][c]
                      + pressure[r + 1][c + 1];
                block2x2[r][c] = s;
                total += s;
            } else {
                block2x2[r][c] = 0;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bracket_grid_block_score(int rows, int cols, const char grid[rows][cols], int pressure[rows][cols], int block2x2[rows][cols])
{
    if (!grid || !pressure || !block2x2 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int total = 0;

    for (int r = 0; r < rows; ++r) {
        char stack_buf[256];
        int top = 0;
        int row_penalty = 0;

        for (int c = 0; c < cols; ++c) {
            char ch = grid[r][c];

            if (ch == '(' || ch == '{' || ch == '[') {
                if (top < (int)(sizeof(stack_buf) / sizeof(stack_buf[0]))) {
                    stack_buf[top++] = ch;
                } else {
                    row_penalty += 2;
                }
            } else if (ch == ')' || ch == '}' || ch == ']') {
                if (top == 0) {
                    row_penalty += 3;
                } else {
                    char open = stack_buf[--top];
                    if (!((open == '(' && ch == ')') ||
                          (open == '{' && ch == '}') ||
                          (open == '[' && ch == ']'))) {
                        row_penalty += 2;
                    }
                }
            }

            pressure[r][c] = row_penalty + top;
        }

        if (top > 0) {
            pressure[r][cols - 1] += top;
        }
    }

    for (int r = 0; r + 1 < rows; ++r) {
        int c = 0;
        int inner_cols = cols - 1;

        if (inner_cols > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_cols);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (c < inner_cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - c));

                const int32_t *p0 = (const int32_t *)&pressure[r][c];
                const int32_t *p1 = (const int32_t *)&pressure[r + 1][c];
                int32_t *dst = (int32_t *)&block2x2[r][c];

                vint32m1_t v00 = __riscv_vle32_v_i32m1(p0, vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1(p0 + 1, vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1(p1, vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1(p1 + 1, vl);

                vint32m1_t vs = __riscv_vadd_vv_i32m1(v00, v01, vl);
                vs = __riscv_vadd_vv_i32m1(vs, v10, vl);
                vs = __riscv_vadd_vv_i32m1(vs, v11, vl);

                __riscv_vse32_v_i32m1(dst, vs, vl);

                vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vs, vl);

                c += (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
            int32_t lane0 = 0;
            __riscv_vse32_v_i32m1(&lane0, vred, 1);
            total += lane0;
        }

        block2x2[r][cols - 1] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        if (r + 1 >= rows) {
            for (int c = 0; c < cols; ++c) {
                block2x2[r][c] = 0;
            }
        }
    }

    return total;
}
