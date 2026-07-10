/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6948
 * Dataset record id: teacher::codenet_8a147794062a4006_variant_b::grounded_direct_v1
 * sample_id: codenet_8a147794062a4006_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int evaluate_candidate_cell(const int *board, int rows, int cols, int row, int col, int *score) {
    int r, c;
    int local = 0;

    if (board == 0 || score == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (row < 0 || row >= rows || col < 0 || col >= cols) {
        return -1;
    }

    for (c = 0; c < col; ++c) {
        if (board[row * cols + c] != 0) {
            return 0;
        }
    }

    for (r = row - 1, c = col - 1; r >= 0 && c >= 0; --r, --c) {
        if (board[r * cols + c] != 0) {
            return 0;
        }
    }

    for (r = row + 1, c = col - 1; r < rows && c >= 0; ++r, --c) {
        if (board[r * cols + c] != 0) {
            return 0;
        }
    }

    {
        int r0 = (row > 0) ? (row - 1) : 0;
        int r1 = (row + 1 < rows) ? (row + 1) : (rows - 1);
        int c0 = (col > 0) ? (col - 1) : 0;
        int c1 = (col + 1 < cols) ? (col + 1) : (cols - 1);

        for (r = r0; r <= r1; ++r) {
            for (c = c0; c <= c1; ++c) {
                local += board[r * cols + c];
            }
        }
    }

    {
        int br = (row / 2) * 2;
        int bc = (col / 2) * 2;

        for (r = br; r < br + 2 && r < rows; ++r) {
            for (c = bc; c < bc + 2 && c < cols; ++c) {
                local += board[r * cols + c];
            }
        }
    }

    *score = local;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_candidate_cell(const int *board, int rows, int cols, int row, int col, int *score)
{
    int r, c;
    int local = 0;

    if (board == 0 || score == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (row < 0 || row >= rows || col < 0 || col >= cols) {
        return -1;
    }

    {
        const int32_t *row_ptr = (const int32_t *)(board + row * cols);
        int remaining = col;
        int off = 0;
        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + off, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                return 0;
            }
            off += (int)vl;
            remaining -= (int)vl;
        }
    }

    for (r = row - 1, c = col - 1; r >= 0 && c >= 0; --r, --c) {
        if (board[r * cols + c] != 0) {
            return 0;
        }
    }

    for (r = row + 1, c = col - 1; r < rows && c >= 0; ++r, --c) {
        if (board[r * cols + c] != 0) {
            return 0;
        }
    }

    {
        const int r0 = (row > 0) ? (row - 1) : 0;
        const int r1 = (row + 1 < rows) ? (row + 1) : (rows - 1);
        const int c0 = (col > 0) ? (col - 1) : 0;
        const int c1 = (col + 1 < cols) ? (col + 1) : (cols - 1);

        for (r = r0; r <= r1; ++r) {
            const int base = r * cols;
            for (c = c0; c <= c1; ++c) {
                local += board[base + c];
            }
        }
    }

    {
        const int br = (row / 2) * 2;
        const int bc = (col / 2) * 2;

        for (r = br; r < br + 2 && r < rows; ++r) {
            const int base = r * cols;
            for (c = bc; c < bc + 2 && c < cols; ++c) {
                local += board[base + c];
            }
        }
    }

    *score = local;
    return 1;
}
