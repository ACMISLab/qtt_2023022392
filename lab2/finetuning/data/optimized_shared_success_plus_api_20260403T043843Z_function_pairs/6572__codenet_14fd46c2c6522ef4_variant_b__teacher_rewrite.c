/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6572
 * Dataset record id: teacher::codenet_14fd46c2c6522ef4_variant_b::typed_lane_retry_v1
 * sample_id: codenet_14fd46c2c6522ef4_variant_b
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
void lattice_zero_and_neighborhood_sum(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r][c] = src[r][c];
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int k = 2; k < limit; ++k) {
        if (dst[k][k] != 0) {
            for (int r = k + k; r < rows; r += k) {
                for (int c = k + k; c < cols; c += k) {
                    dst[r][c] = 0;
                }
            }
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    int accum[rows][cols];
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            accum[r][c] = dst[r][c];
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int s = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    s += dst[r + dr][c + dc];
                }
            }
            accum[r][c] = s;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            dst[r][c] = accum[r][c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void lattice_zero_and_neighborhood_sum(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c], vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], v, vl);
            c += (int)vl;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int k = 2; k < limit; ++k) {
        if (dst[k][k] != 0) {
            for (int r = k + k; r < rows; r += k) {
                for (int c = k + k; c < cols; c += k) {
                    dst[r][c] = 0;
                }
            }
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    int accum[rows][cols];
    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&dst[r][c], vl);
            __riscv_vse32_v_i32m1((int32_t *)&accum[r][c], v, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int32_t *a0 = (const int32_t *)&accum[r - 1][c - 1];
            const int32_t *b0 = (const int32_t *)&accum[r][c - 1];
            const int32_t *c0 = (const int32_t *)&accum[r + 1][c - 1];

            vint32m1_t s = __riscv_vle32_v_i32m1(a0, vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(a0 + 1, vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(a0 + 2, vl), vl);

            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(b0, vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(b0 + 1, vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(b0 + 2, vl), vl);

            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(c0, vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(c0 + 1, vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(c0 + 2, vl), vl);

            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], s, vl);
            c += (int)vl;
        }
    }
}
