/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0551
 * Dataset record id: teacher::codenet_128e1f7292a43fea_variant_b::grounded_direct_v1
 * sample_id: codenet_128e1f7292a43fea_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int place_value_with_min_conflict(int *grid, int n, int col, int value, int block_size) {
    if (grid == 0 || n <= 0 || col < 0 || col >= n || block_size <= 0) {
        return -1;
    }

    int best_row = -1;
    int best_conflict = 0x7fffffff;
    int best_local_sum = 0x7fffffff;

    for (int row = 0; row < n; ++row) {
        if (grid[row * n + col] != 0) {
            continue;
        }

        int conflict = 0;

        for (int j = 0; j < n; ++j) {
            if (grid[row * n + j] == value) {
                conflict++;
            }
        }

        for (int i = 0; i < n; ++i) {
            if (grid[i * n + col] == value) {
                conflict++;
            }
        }

        int block_row_start = (row / block_size) * block_size;
        int block_col_start = (col / block_size) * block_size;
        for (int i = block_row_start; i < block_row_start + block_size && i < n; ++i) {
            for (int j = block_col_start; j < block_col_start + block_size && j < n; ++j) {
                if (grid[i * n + j] == value) {
                    conflict++;
                }
            }
        }

        int local_sum = 0;
        int r0 = (row > 0) ? (row - 1) : row;
        int r1 = (row + 1 < n) ? (row + 1) : row;
        int c0 = (col > 0) ? (col - 1) : col;
        int c1 = (col + 1 < n) ? (col + 1) : col;
        for (int i = r0; i <= r1; ++i) {
            for (int j = c0; j <= c1; ++j) {
                local_sum += grid[i * n + j];
            }
        }

        if (conflict < best_conflict || (conflict == best_conflict && local_sum < best_local_sum)) {
            best_conflict = conflict;
            best_local_sum = local_sum;
            best_row = row;
        }
    }

    if (best_row >= 0 && best_conflict == 0) {
        grid[best_row * n + col] = value;
    }

    return best_row;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int place_value_with_min_conflict(int *grid, int n, int col, int value, int block_size)
{
    if (grid == 0 || n <= 0 || col < 0 || col >= n || block_size <= 0) {
        return -1;
    }

    int best_row = -1;
    int best_conflict = 0x7fffffff;
    int best_local_sum = 0x7fffffff;

    ptrdiff_t col_stride = (ptrdiff_t)n * (ptrdiff_t)sizeof(int);

    for (int row = 0; row < n; ++row) {
        if (grid[row * n + col] != 0) {
            continue;
        }

        int conflict = 0;

        int j = 0;
        int *row_ptr = grid + row * n;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vrow = __riscv_vle32_v_i32m1(row_ptr + j, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vrow, value, vl);
            conflict += (int)__riscv_vcpop_m_b32(meq, vl);
            j += (int)vl;
        }

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vcol = __riscv_vlse32_v_i32m1(grid + (ptrdiff_t)i * n + col, col_stride, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vcol, value, vl);
            conflict += (int)__riscv_vcpop_m_b32(meq, vl);
            i += (int)vl;
        }

        int block_row_start = (row / block_size) * block_size;
        int block_col_start = (col / block_size) * block_size;
        int block_row_end = block_row_start + block_size;
        int block_col_end = block_col_start + block_size;
        if (block_row_end > n) {
            block_row_end = n;
        }
        if (block_col_end > n) {
            block_col_end = n;
        }

        int block_width = block_col_end - block_col_start;
        for (int br = block_row_start; br < block_row_end; ++br) {
            int *block_ptr = grid + br * n + block_col_start;
            int off = 0;
            while (off < block_width) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(block_width - off));
                vint32m1_t vblk = __riscv_vle32_v_i32m1(block_ptr + off, vl);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vblk, value, vl);
                conflict += (int)__riscv_vcpop_m_b32(meq, vl);
                off += (int)vl;
            }
        }

        int local_sum = 0;
        int r0 = (row > 0) ? (row - 1) : row;
        int r1 = (row + 1 < n) ? (row + 1) : row;
        int c0 = (col > 0) ? (col - 1) : col;
        int c1 = (col + 1 < n) ? (col + 1) : col;
        for (int rr = r0; rr <= r1; ++rr) {
            for (int cc = c0; cc <= c1; ++cc) {
                local_sum += grid[rr * n + cc];
            }
        }

        if (conflict < best_conflict || (conflict == best_conflict && local_sum < best_local_sum)) {
            best_conflict = conflict;
            best_local_sum = local_sum;
            best_row = row;
        }
    }

    if (best_row >= 0 && best_conflict == 0) {
        grid[best_row * n + col] = value;
    }

    return best_row;
}
