/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5056
 * Dataset record id: teacher::codenet_c607dc960c0f6458_variant_b::grounded_direct_v1
 * sample_id: codenet_c607dc960c0f6458_variant_b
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
void mirrored_neighborhood_sum(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                int mr = rows - 1 - nr;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int mc = cols - 1 - nc;
                    sum += src[mr][mc];
                }
            }

            dst[r][c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mirrored_neighborhood_sum(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int rr = 0; rr < rows; ++rr) {
        int *drow = dst[rows - 1 - rr];

        int left_sum = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int nr = rr + dr;
            if (nr < 0 || nr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = dc;
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                left_sum += src[nr][nc];
            }
        }
        drow[cols - 1] = left_sum;

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

                if (rr > 0) {
                    const int *row = src[rr - 1];
                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vl);
                    vint32m1_t sum = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v2, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, sum, vl);
                }

                {
                    const int *row = src[rr];
                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vl);
                    vint32m1_t sum = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v2, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, sum, vl);
                }

                if (rr + 1 < rows) {
                    const int *row = src[rr + 1];
                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vl);
                    vint32m1_t sum = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, v2, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, sum, vl);
                }

                __riscv_vsse32_v_i32m1((int32_t *)(drow + (cols - 1 - c)),
                                       -((ptrdiff_t)sizeof(int)), acc, vl);
                c += (int)vl;
            }
        }

        if (cols > 1) {
            int right_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = rr + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = (cols - 1) + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    right_sum += src[nr][nc];
                }
            }
            drow[0] = right_sum;
        }
    }
}
