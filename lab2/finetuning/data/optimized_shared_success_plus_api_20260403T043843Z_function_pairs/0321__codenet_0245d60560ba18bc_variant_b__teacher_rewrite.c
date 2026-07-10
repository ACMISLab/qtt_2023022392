/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0321
 * Dataset record id: teacher::codenet_0245d60560ba18bc_variant_b::grounded_direct_v1
 * sample_id: codenet_0245d60560ba18bc_variant_b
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
int matrix_block_neighbor_mix(const int *src, int *dst, int rows, int cols, int stride)
{
    int r, c, rb, cb;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (r = 0; r < rows; ++r) {
        const int *srow = src + r * stride;
        int *drow = dst + r * stride;
        for (c = 0; c < cols; ++c) {
            drow[c] = srow[c];
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (rb = 1; rb < rows - 1; rb += 4) {
        int rend = rb + 4;
        if (rend > rows - 1) {
            rend = rows - 1;
        }

        for (cb = 1; cb < cols - 1; cb += 8) {
            int cend = cb + 8;
            if (cend > cols - 1) {
                cend = cols - 1;
            }

            for (r = rb; r < rend; ++r) {
                const int *up = src + (r - 1) * stride;
                const int *mid = src + r * stride;
                const int *down = src + (r + 1) * stride;
                int *out = dst + r * stride;
                int lane_mix[8];

                for (c = 0; c < 8; ++c) {
                    lane_mix[c] = 0;
                }

                for (c = cb; c < cend; ++c) {
                    int sum9 = up[c - 1] + up[c] + up[c + 1]
                             + mid[c - 1] + mid[c] + mid[c + 1]
                             + down[c - 1] + down[c] + down[c + 1];
                    int lane = (c - cb) & 7;
                    lane_mix[lane] ^= (up[c] - down[c]) + (mid[c - 1] ^ mid[c + 1]);
                    out[c] = (sum9 - mid[c]) / 8;
                }

                for (c = cb; c < cend; ++c) {
                    int lane = (c - cb) & 7;
                    out[c] ^= lane_mix[lane] ^ lane_mix[(lane + 4) & 7];
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_block_neighbor_mix(const int *src, int *dst, int rows, int cols, int stride)
{
    int r, c, rb, cb;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (r = 0; r < rows; ++r) {
        const int *srow = src + r * stride;
        int *drow = dst + r * stride;
        int i = 0;
        while (i < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(srow + i, vl);
            __riscv_vse32_v_i32m1(drow + i, v, vl);
            i += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (rb = 1; rb < rows - 1; rb += 4) {
        int rend = rb + 4;
        if (rend > rows - 1) {
            rend = rows - 1;
        }

        for (cb = 1; cb < cols - 1; cb += 8) {
            int cend = cb + 8;
            if (cend > cols - 1) {
                cend = cols - 1;
            }

            for (r = rb; r < rend; ++r) {
                const int *up = src + (r - 1) * stride;
                const int *mid = src + r * stride;
                const int *down = src + (r + 1) * stride;
                int *out = dst + r * stride;
                int lane_mix[8] = {0};

                for (c = cb; c < cend; ++c) {
                    int lane = (c - cb) & 7;
                    lane_mix[lane] ^= (up[c] - down[c]) + (mid[c - 1] ^ mid[c + 1]);
                }

                {
                    int cvec = cb;
                    while (cvec < cend) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(cend - cvec));
                        vint32m1_t up_l = __riscv_vle32_v_i32m1(up + cvec - 1, vl);
                        vint32m1_t up_c = __riscv_vle32_v_i32m1(up + cvec, vl);
                        vint32m1_t up_r = __riscv_vle32_v_i32m1(up + cvec + 1, vl);
                        vint32m1_t mid_l = __riscv_vle32_v_i32m1(mid + cvec - 1, vl);
                        vint32m1_t mid_r = __riscv_vle32_v_i32m1(mid + cvec + 1, vl);
                        vint32m1_t down_l = __riscv_vle32_v_i32m1(down + cvec - 1, vl);
                        vint32m1_t down_c = __riscv_vle32_v_i32m1(down + cvec, vl);
                        vint32m1_t down_r = __riscv_vle32_v_i32m1(down + cvec + 1, vl);

                        vint32m1_t sum = __riscv_vadd_vv_i32m1(up_l, up_c, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, up_r, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, mid_l, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, mid_r, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, down_l, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, down_c, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, down_r, vl);

                        vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 8, vl);
                        __riscv_vse32_v_i32m1(out + cvec, avg, vl);

                        cvec += (int)vl;
                    }
                }

                for (c = cb; c < cend; ++c) {
                    int lane = (c - cb) & 7;
                    out[c] ^= lane_mix[lane] ^ lane_mix[(lane + 4) & 7];
                }
            }
        }
    }

    return 0;
}
