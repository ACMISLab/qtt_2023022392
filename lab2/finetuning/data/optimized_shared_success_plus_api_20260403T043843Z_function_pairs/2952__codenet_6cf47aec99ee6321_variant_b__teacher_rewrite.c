/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2952
 * Dataset record id: teacher::codenet_6cf47aec99ee6321_variant_b::grounded_direct_v1
 * sample_id: codenet_6cf47aec99ee6321_variant_b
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
int collect_next_frontier_cells(
    int rows,
    int cols,
    const int grid[rows][cols],
    const int frontier[][2],
    int frontier_count,
    int target_value,
    int next_frontier[][2],
    int next_capacity)
{
    int next_count = 0;

    for (int i = 0; i < frontier_count; ++i) {
        int r = frontier[i][0];
        int c = frontier[i][1];
        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            continue;
        }

        for (int d = 0; d < 4; ++d) {
            int nr = r;
            int nc = c;

            if (d == 0) {
                nr = r - 1;
            } else if (d == 1) {
                nr = r + 1;
            } else if (d == 2) {
                nc = c - 1;
            } else {
                nc = c + 1;
            }

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (grid[nr][nc] != target_value) {
                continue;
            }

            int exists = 0;
            for (int k = 0; k < next_count; ++k) {
                if (next_frontier[k][0] == nr && next_frontier[k][1] == nc) {
                    exists = 1;
                    break;
                }
            }

            if (!exists) {
                if (next_count >= next_capacity) {
                    return next_count;
                }
                next_frontier[next_count][0] = nr;
                next_frontier[next_count][1] = nc;
                ++next_count;
            }
        }
    }

    return next_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_next_frontier_cells(int rows, int cols, const int grid[rows][cols],
                                const int frontier[][2], int frontier_count,
                                int target_value, int next_frontier[][2],
                                int next_capacity)
{
    int next_count = 0;
    const ptrdiff_t pair_stride = (ptrdiff_t)(2 * sizeof(int));

    for (int i = 0; i < frontier_count; ++i) {
        int r = frontier[i][0];
        int c = frontier[i][1];
        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            continue;
        }

        for (int d = 0; d < 4; ++d) {
            int nr = r;
            int nc = c;

            if (d == 0) {
                nr = r - 1;
            } else if (d == 1) {
                nr = r + 1;
            } else if (d == 2) {
                nc = c - 1;
            } else {
                nc = c + 1;
            }

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (grid[nr][nc] != target_value) {
                continue;
            }

            int exists = 0;
            for (int k = 0; k < next_count;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(next_count - k));

                const int32_t *row_base = (const int32_t *)&next_frontier[k][0];
                const int32_t *col_base = (const int32_t *)&next_frontier[k][1];

                vint32m1_t vrows = __riscv_vlse32_v_i32m1(row_base, pair_stride, vl);
                vint32m1_t vcols = __riscv_vlse32_v_i32m1(col_base, pair_stride, vl);

                vbool32_t mrow = __riscv_vmseq_vx_i32m1_b32(vrows, nr, vl);
                vbool32_t mcol = __riscv_vmseq_vx_i32m1_b32(vcols, nc, vl);
                vbool32_t mmatch = __riscv_vmand_mm_b32(mrow, mcol, vl);

                if (__riscv_vcpop_m_b32(mmatch, vl) != 0) {
                    exists = 1;
                    break;
                }

                k += (int)vl;
            }

            if (!exists) {
                if (next_count >= next_capacity) {
                    return next_count;
                }
                next_frontier[next_count][0] = nr;
                next_frontier[next_count][1] = nc;
                ++next_count;
            }
        }
    }

    return next_count;
}
