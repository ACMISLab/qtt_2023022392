/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6827
 * Dataset record id: teacher::codenet_5fddc791147dfca2_variant_b::grounded_direct_v1
 * sample_id: codenet_5fddc791147dfca2_variant_b
 * split: val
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
int matrix_neighborhood_shuffle(const int *src, int *dst, int rows, int cols, int stride, unsigned int seed)
{
    int i, j, b;
    unsigned int state;
    int block_rows, block_cols, total_blocks;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    state = seed ? seed : 1u;

    for (i = 0; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            dst[i * stride + j] = src[i * stride + j];
        }
    }

    for (i = 1; i < rows - 1; ++i) {
        for (j = 1; j < cols - 1; ++j) {
            int center = src[i * stride + j];
            int up = src[(i - 1) * stride + j];
            int down = src[(i + 1) * stride + j];
            int left = src[i * stride + (j - 1)];
            int right = src[i * stride + (j + 1)];
            dst[i * stride + j] = (center * 4 + up + down + left + right + 4) / 8;
        }
    }

    block_rows = rows / 2;
    block_cols = cols / 2;
    total_blocks = block_rows * block_cols;
    if (total_blocks <= 1) {
        return 0;
    }

    for (b = 0; b < total_blocks; ++b) {
        int br0, bc0, br1, bc1;
        int r0, c0, r1, c1;

        br0 = b / block_cols;
        bc0 = b % block_cols;

        state = state * 1664525u + 1013904223u;
        br1 = (int)(state % (unsigned int)block_rows);
        state = state * 1664525u + 1013904223u;
        bc1 = (int)(state % (unsigned int)block_cols);

        r0 = br0 * 2;
        c0 = bc0 * 2;
        r1 = br1 * 2;
        c1 = bc1 * 2;

        for (i = 0; i < 2; ++i) {
            int rr0 = r0 + i;
            int rr1 = r1 + i;
            if (rr0 >= rows || rr1 >= rows) {
                continue;
            }
            for (j = 0; j < 2; ++j) {
                int cc0 = c0 + j;
                int cc1 = c1 + j;
                int idx0, idx1, t;
                if (cc0 >= cols || cc1 >= cols) {
                    continue;
                }
                idx0 = rr0 * stride + cc0;
                idx1 = rr1 * stride + cc1;
                t = dst[idx0];
                dst[idx0] = dst[idx1];
                dst[idx1] = t;
            }
        }
    }

    return total_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighborhood_shuffle(const int *src, int *dst, int rows, int cols, int stride, unsigned int seed)
{
    int i, j, b;
    unsigned int state;
    int block_rows, block_cols, total_blocks;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    state = seed ? seed : 1u;

    for (i = 0; i < rows; ++i) {
        int base = i * stride;
        int k = 0;
        while (k < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - k));
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + base + k), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + base + k), vsrc, vl);
            k += (int)vl;
        }
    }

    for (i = 1; i < rows - 1; ++i) {
        int row_center = i * stride;
        int row_up = (i - 1) * stride;
        int row_down = (i + 1) * stride;
        int k = 0;
        int count = cols - 2;

        while (k < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(src + row_center + 1 + k), vl);
            vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(src + row_up + 1 + k), vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(src + row_down + 1 + k), vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(src + row_center + k), vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(src + row_center + 2 + k), vl);

            vint32m1_t v2 = __riscv_vadd_vv_i32m1(vcenter, vcenter, vl);
            vint32m1_t v4 = __riscv_vadd_vv_i32m1(v2, v2, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v4, vup, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
            vsum = __riscv_vadd_vx_i32m1(vsum, 4, vl);
            vsum = __riscv_vdiv_vx_i32m1(vsum, 8, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + row_center + 1 + k), vsum, vl);

            k += (int)vl;
        }
    }

    block_rows = rows / 2;
    block_cols = cols / 2;
    total_blocks = block_rows * block_cols;
    if (total_blocks <= 1) {
        return 0;
    }

    for (b = 0; b < total_blocks; ++b) {
        int br0, bc0, br1, bc1;
        int r0, c0, r1, c1;

        br0 = b / block_cols;
        bc0 = b % block_cols;

        state = state * 1664525u + 1013904223u;
        br1 = (int)(state % (unsigned int)block_rows);
        state = state * 1664525u + 1013904223u;
        bc1 = (int)(state % (unsigned int)block_cols);

        r0 = br0 * 2;
        c0 = bc0 * 2;
        r1 = br1 * 2;
        c1 = bc1 * 2;

        for (i = 0; i < 2; ++i) {
            int rr0 = r0 + i;
            int rr1 = r1 + i;
            if (rr0 >= rows || rr1 >= rows) {
                continue;
            }
            for (j = 0; j < 2; ++j) {
                int cc0 = c0 + j;
                int cc1 = c1 + j;
                int idx0, idx1, t;
                if (cc0 >= cols || cc1 >= cols) {
                    continue;
                }
                idx0 = rr0 * stride + cc0;
                idx1 = rr1 * stride + cc1;
                t = dst[idx0];
                dst[idx0] = dst[idx1];
                dst[idx1] = t;
            }
        }
    }

    return total_blocks;
}
