/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1469
 * Dataset record id: teacher::codenet_3502a11610ed7486_variant_b::grounded_direct_v1
 * sample_id: codenet_3502a11610ed7486_variant_b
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
int matrix_stride_prune_prefix(int rows, int cols, unsigned char active[rows][cols], int prefix[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int kept = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int neighborhood = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    neighborhood += (active[rr][cc] != 0);
                }
            }

            if (active[r][c] && neighborhood >= 3) {
                int step_r = r + 1;
                int step_c = c + 1;
                for (int rr = r + step_r; rr < rows; rr += step_r) {
                    for (int cc = c + step_c; cc < cols; cc += step_c) {
                        active[rr][cc] = 0;
                    }
                }
                kept++;
            }

            prefix[r][c] = kept;
        }
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_stride_prune_prefix(int rows, int cols, unsigned char active[rows][cols], int prefix[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int kept = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int neighborhood = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    neighborhood += (active[rr][cc] != 0);
                }
            }

            if (active[r][c] && neighborhood >= 3) {
                const int step_r = r + 1;
                const int step_c = c + 1;
                for (int rr = r + step_r; rr < rows; rr += step_r) {
                    unsigned char *row = active[rr];
                    for (int cc = c + step_c; cc < cols; ) {
                        size_t max_elems = (size_t)((cols - 1 - cc) / step_c + 1);
                        size_t vl = __riscv_vsetvl_e8m1(max_elems);
                        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                        __riscv_vsse8_v_u8m1((uint8_t *)(row + cc), (long)step_c, vzero, vl);
                        cc += (int)vl * step_c;
                    }
                }
                kept++;
            }

            prefix[r][c] = kept;
        }
    }

    return kept;
}
