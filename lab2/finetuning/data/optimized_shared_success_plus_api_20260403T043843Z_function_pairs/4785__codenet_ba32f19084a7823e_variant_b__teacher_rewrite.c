/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4785
 * Dataset record id: teacher::codenet_ba32f19084a7823e_variant_b::grounded_direct_v1
 * sample_id: codenet_ba32f19084a7823e_variant_b
 * split: train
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
int relax_grid_labels(const unsigned char *grid, int rows, int cols, int *labels, int max_iter) {
    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        labels[idx] = grid[idx] ? (idx + 1) : 0;
    }

    int iter_used = 0;
    for (int iter = 0; iter < max_iter; ++iter) {
        int changed = 0;
        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = row_base + c;
                int cur = labels[idx];
                if (cur == 0) {
                    continue;
                }

                int best = cur;
                if (r > 0) {
                    int up = labels[idx - cols];
                    if (up != 0 && up < best) best = up;
                }
                if (c > 0) {
                    int left = labels[idx - 1];
                    if (left != 0 && left < best) best = left;
                }
                if (r + 1 < rows) {
                    int down = labels[idx + cols];
                    if (down != 0 && down < best) best = down;
                }
                if (c + 1 < cols) {
                    int right = labels[idx + 1];
                    if (right != 0 && right < best) best = right;
                }

                if (best != cur) {
                    labels[idx] = best;
                    changed = 1;
                }
            }
        }
        ++iter_used;
        if (!changed) {
            break;
        }
    }

    return iter_used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_grid_labels(const unsigned char *grid, int rows, int cols, int *labels, int max_iter)
{
    int total = rows * cols;
    for (int idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(total - idx));
        vuint8m1_t g8 = __riscv_vle8_v_u8m1(grid + idx, vl);
        vuint32m4_t g32 = __riscv_vzext_vf4_u32m4(g8, vl);
        g32 = __riscv_vminu_vx_u32m4(g32, 1u, vl);

        vuint32m4_t pos = __riscv_vid_v_u32m4(vl);
        pos = __riscv_vadd_vx_u32m4(pos, (unsigned)idx + 1u, vl);
        vuint32m4_t out = __riscv_vmul_vv_u32m4(pos, g32, vl);
        __riscv_vse32_v_u32m4((unsigned int *)(labels + idx), out, vl);
        idx += (int)vl;
    }

    int iter_used = 0;
    for (int iter = 0; iter < max_iter; ++iter) {
        int changed = 0;
        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = row_base + c;
                int cur = labels[idx];
                if (cur == 0) {
                    continue;
                }

                int best = cur;
                if (r > 0) {
                    int up = labels[idx - cols];
                    if (up != 0 && up < best)
                        best = up;
                }
                if (c > 0) {
                    int left = labels[idx - 1];
                    if (left != 0 && left < best)
                        best = left;
                }
                if (r + 1 < rows) {
                    int down = labels[idx + cols];
                    if (down != 0 && down < best)
                        best = down;
                }
                if (c + 1 < cols) {
                    int right = labels[idx + 1];
                    if (right != 0 && right < best)
                        best = right;
                }

                if (best != cur) {
                    labels[idx] = best;
                    changed = 1;
                }
            }
        }

        ++iter_used;
        if (!changed) {
            break;
        }
    }

    return iter_used;
}
