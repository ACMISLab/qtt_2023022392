/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1036
 * Dataset record id: teacher::codenet_24c9ce801c9068b3_variant_b::grounded_direct_v1
 * sample_id: codenet_24c9ce801c9068b3_variant_b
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
int trace_parent_and_accumulate(
    int rows,
    int cols,
    const int grid[rows][cols],
    int parent_row[rows][cols],
    int parent_col[rows][cols],
    int start_row,
    int start_col,
    int *root_row,
    int *root_col,
    int acc[rows][cols])
{
    if (rows <= 0 || cols <= 0 || root_row == 0 || root_col == 0) {
        return -1;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return -2;
    }

    int r = start_row;
    int c = start_col;
    int limit = rows * cols + 1;
    int visited = 0;

    while (visited < limit) {
        int sum = 0;
        int rr = r - 1;
        while (rr <= r + 1) {
            int cc = c - 1;
            while (cc <= c + 1) {
                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    sum += grid[rr][cc];
                }
                cc++;
            }
            rr++;
        }
        acc[r][c] = sum;

        int pr = parent_row[r][c];
        int pc = parent_col[r][c];

        if (pr < 0 || pr >= rows || pc < 0 || pc >= cols) {
            parent_row[r][c] = r;
            parent_col[r][c] = c;
            *root_row = r;
            *root_col = c;
            break;
        }

        if (pr == r && pc == c) {
            *root_row = r;
            *root_col = c;
            acc[r][c] = 0;
            break;
        }

        r = pr;
        c = pc;
        visited++;
    }

    if (visited >= limit) {
        *root_row = r;
        *root_col = c;
        return -3;
    }

    int cr = start_row;
    int cc = start_col;
    int compressed = 0;

    while ((cr != *root_row || cc != *root_col) && compressed < limit) {
        int nr = parent_row[cr][cc];
        int nc = parent_col[cr][cc];

        parent_row[cr][cc] = *root_row;
        parent_col[cr][cc] = *root_col;

        int block_sum = 0;
        int br = cr;
        while (br <= cr + 1 && br < rows) {
            int bc = cc;
            while (bc <= cc + 1 && bc < cols) {
                block_sum += grid[br][bc];
                bc++;
            }
            br++;
        }
        acc[cr][cc] += block_sum;

        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            break;
        }

        cr = nr;
        cc = nc;
        compressed++;
    }

    return visited + compressed + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trace_parent_and_accumulate(int rows, int cols, const int grid[rows][cols], int parent_row[rows][cols], int parent_col[rows][cols], int start_row, int start_col, int *root_row, int *root_col, int acc[rows][cols])
{
    if (rows <= 0 || cols <= 0 || root_row == 0 || root_col == 0) {
        return -1;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return -2;
    }

    int r = start_row;
    int c = start_col;
    int limit = rows * cols + 1;
    int visited = 0;

    while (visited < limit) {
        int c0 = c - 1;
        int c1 = c + 1;
        if (c0 < 0) {
            c0 = 0;
        }
        if (c1 >= cols) {
            c1 = cols - 1;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c0 + 1));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int rr = r - 1; rr <= r + 1; ++rr) {
            if ((unsigned)rr < (unsigned)rows) {
                const int *row_ptr = &grid[rr][c0];
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row_ptr, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            }
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
        int sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);
        acc[r][c] = sum;

        int pr = parent_row[r][c];
        int pc = parent_col[r][c];

        if (pr < 0 || pr >= rows || pc < 0 || pc >= cols) {
            parent_row[r][c] = r;
            parent_col[r][c] = c;
            *root_row = r;
            *root_col = c;
            break;
        }

        if (pr == r && pc == c) {
            *root_row = r;
            *root_col = c;
            acc[r][c] = 0;
            break;
        }

        r = pr;
        c = pc;
        visited++;
    }

    if (visited >= limit) {
        *root_row = r;
        *root_col = c;
        return -3;
    }

    int cr = start_row;
    int cc = start_col;
    int compressed = 0;

    while ((cr != *root_row || cc != *root_col) && compressed < limit) {
        int nr = parent_row[cr][cc];
        int nc = parent_col[cr][cc];

        parent_row[cr][cc] = *root_row;
        parent_col[cr][cc] = *root_col;

        int c1 = cc + 1;
        if (c1 >= cols) {
            c1 = cols - 1;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - cc + 1));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int br = cr; br <= cr + 1 && br < rows; ++br) {
            const int *row_ptr = &grid[br][cc];
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row_ptr, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
        int block_sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);
        acc[cr][cc] += block_sum;

        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            break;
        }

        cr = nr;
        cc = nc;
        compressed++;
    }

    return visited + compressed + 1;
}
