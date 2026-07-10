/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1197
 * Dataset record id: teacher::codenet_2ab80d2bfa9d53a1_variant_b::grounded_direct_v1
 * sample_id: codenet_2ab80d2bfa9d53a1_variant_b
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
int blocked_neighbor_accumulate(int rows, int cols, const int src[rows][cols], int acc[rows][cols], int block_h, int block_w)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (block_h <= 0) {
        block_h = 1;
    }
    if (block_w <= 0) {
        block_w = 1;
    }

    acc[0][0] = src[0][0];
    for (int c = 1; c < cols; ++c) {
        acc[0][c] = acc[0][c - 1] + src[0][c];
    }
    for (int r = 1; r < rows; ++r) {
        acc[r][0] = acc[r - 1][0] + src[r][0];
    }

    for (int br = 1; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 1; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int north = acc[r - 1][c];
                    int west = acc[r][c - 1];
                    int northwest = acc[r - 1][c - 1];
                    int neighborhood = src[r][c] + src[r - 1][c] + src[r][c - 1];
                    acc[r][c] = neighborhood + (north + west + northwest) / 3;
                }
            }
        }
    }

    return acc[rows - 1][cols - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_neighbor_accumulate_rvv(
    int rows, int cols,
    const int src[rows][cols],
    int acc[rows][cols],
    int block_h, int block_w)
{
    if (rows <= 0 || cols <= 0) return 0;
    if (block_h <= 0) block_h = 1;
    if (block_w <= 0) block_w = 1;

    acc[0][0] = src[0][0];
    for (int c = 1; c < cols; ++c)
        acc[0][c] = acc[0][c - 1] + src[0][c];

    for (int r = 1; r < rows; ++r)
        acc[r][0] = acc[r - 1][0] + src[r][0];

    int *neigh_buf = malloc((size_t)block_w * sizeof(*neigh_buf));
    if (!neigh_buf) {
        return 0;   // 或者返回错误码
    }

    for (int br = 1; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 1; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            int current_block_width = c_end - bc;

            for (int r = br; r < r_end; ++r) {
                for (int c = 0; c < current_block_width; ) {
                    size_t vl = __riscv_vsetvl_e32m2((size_t)(current_block_width - c));

                    vint32m2_t v_src_curr = __riscv_vle32_v_i32m2(&src[r][bc + c], vl);
                    vint32m2_t v_src_up   = __riscv_vle32_v_i32m2(&src[r - 1][bc + c], vl);
                    vint32m2_t v_src_left = __riscv_vle32_v_i32m2(&src[r][bc + c - 1], vl);

                    vint32m2_t v_neigh = __riscv_vadd_vv_i32m2(v_src_curr, v_src_up, vl);
                    v_neigh = __riscv_vadd_vv_i32m2(v_neigh, v_src_left, vl);

                    __riscv_vse32_v_i32m2(&neigh_buf[c], v_neigh, vl);
                    c += (int)vl;
                }

                for (int c = bc; c < c_end; ++c) {
                    int local_c = c - bc;
                    int north = acc[r - 1][c];
                    int west = acc[r][c - 1];
                    int northwest = acc[r - 1][c - 1];
                    int neighborhood = neigh_buf[local_c];

                    acc[r][c] = neighborhood + (north + west + northwest) / 3;
                }
            }
        }
    }

    free(neigh_buf);
    return acc[rows - 1][cols - 1];
}
