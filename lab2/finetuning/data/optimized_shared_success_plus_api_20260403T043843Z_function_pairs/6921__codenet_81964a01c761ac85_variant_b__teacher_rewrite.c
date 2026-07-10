/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6921
 * Dataset record id: teacher::codenet_81964a01c761ac85_variant_b::grounded_direct_v1
 * sample_id: codenet_81964a01c761ac85_variant_b
 * split: val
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
int count_increasing_neighborhood_paths(const int *grid, int rows, int cols, int depth, int max_depth, int begin_col, int prev_score)
{
    if (grid == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (max_depth > rows) {
        max_depth = rows;
    }
    if (depth >= max_depth) {
        return 1;
    }
    if (begin_col < 0) {
        begin_col = 0;
    }
    if (begin_col >= cols) {
        return 0;
    }

    int count = 0;
    for (int c = begin_col; c < cols; ++c) {
        int score = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int r = depth + dr;
            if (r < 0 || r >= rows) {
                continue;
            }
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            for (int cc = c0; cc <= c1; ++cc) {
                score += grid[r * cols + cc];
            }
        }
        if (score >= prev_score) {
            count += count_increasing_neighborhood_paths(grid, rows, cols, depth + 1, max_depth, c + 1, score);
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_neighborhood_paths(const int *grid, int rows, int cols, int depth, int max_depth, int begin_col, int prev_score)
{
    if (grid == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (max_depth > rows) {
        max_depth = rows;
    }
    if (depth >= max_depth) {
        return 1;
    }
    if (begin_col < 0) {
        begin_col = 0;
    }
    if (begin_col >= cols) {
        return 0;
    }

    int count = 0;
    int c = begin_col;

    if (c == 0) {
        int score = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int r = depth + dr;
            if (r < 0 || r >= rows) {
                continue;
            }
            int c0 = 0;
            int c1 = (cols > 1) ? 1 : 0;
            int row_base = r * cols;
            for (int cc = c0; cc <= c1; ++cc) {
                score += grid[row_base + cc];
            }
        }
        if (score >= prev_score) {
            count += count_increasing_neighborhood_paths(grid, rows, cols, depth + 1, max_depth, 1, score);
        }
        c = 1;
    }

    int interior_end = cols - 1;
    if (c < interior_end) {
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
            vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int r = depth + dr;
                if (r < 0 || r >= rows) {
                    continue;
                }
                int row_base = r * cols;
                const int *row_ptr = grid + row_base;

                vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + (c - 1), vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + (c + 1), vl);

                vint32m1_t vrow = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                vrow = __riscv_vadd_vv_i32m1(vrow, vright, vl);
                vscore = __riscv_vadd_vv_i32m1(vscore, vrow, vl);
            }

            vbool32_t m = __riscv_vmsge_vx_i32m1_b32(vscore, prev_score, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            for (;;) {
                long idx = __riscv_vfirst_m_b32(m, vl);
                if (idx < 0) {
                    break;
                }
                vint32m1_t vtmp = __riscv_vslidedown_vx_i32m1(vscore, (size_t)idx, vl);
                int score = __riscv_vmv_x_s_i32m1_i32(vtmp);
                int col = c + (int)idx;
                count += count_increasing_neighborhood_paths(grid, rows, cols, depth + 1, max_depth, col + 1, score);

                vbool32_t one = __riscv_vmseq_vx_u32m1_b32(vid, (unsigned)idx, vl);
                m = __riscv_vmand_mm_b32(m, __riscv_vmnot_m_b32(one, vl), vl);
            }

            c += (int)vl;
        }
    }

    for (; c < cols; ++c) {
        int score = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int r = depth + dr;
            if (r < 0 || r >= rows) {
                continue;
            }
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int row_base = r * cols;
            for (int cc = c0; cc <= c1; ++cc) {
                score += grid[row_base + cc];
            }
        }
        if (score >= prev_score) {
            count += count_increasing_neighborhood_paths(grid, rows, cols, depth + 1, max_depth, c + 1, score);
        }
    }

    return count;
}
