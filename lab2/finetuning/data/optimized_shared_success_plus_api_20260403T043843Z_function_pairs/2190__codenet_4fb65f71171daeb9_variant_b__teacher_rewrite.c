/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2190
 * Dataset record id: teacher::codenet_4fb65f71171daeb9_variant_b::grounded_direct_v1
 * sample_id: codenet_4fb65f71171daeb9_variant_b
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
int tiled_neighbor_smooth_monotonic(const int *src, int rows, int cols, int tile_h, int tile_w, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return -1;
    }

    int adjusted = 0;

    for (int tr = 0; tr < rows; tr += tile_h) {
        int r_end = tr + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int tc = 0; tc < cols; tc += tile_w) {
            int c_end = tc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = tr; r < r_end; ++r) {
                for (int c = tc; c < c_end; ++c) {
                    int r0 = (r > tr) ? (r - 1) : r;
                    int r1 = (r + 1 < r_end) ? (r + 1) : r;
                    int c0 = (c > tc) ? (c - 1) : c;
                    int c1 = (c + 1 < c_end) ? (c + 1) : c;

                    long long sum = 0;
                    int count = 0;

                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = src + rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }

                    dst[r * cols + c] = (int)(sum / count);
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *row_ptr = dst + r * cols;
        for (int c = 1; c < cols; ++c) {
            if (row_ptr[c] < row_ptr[c - 1]) {
                row_ptr[c] = row_ptr[c - 1];
                ++adjusted;
            }
        }
    }

    return adjusted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_neighbor_smooth_monotonic(const int *src, int rows, int cols, int tile_h, int tile_w, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return -1;
    }

    int adjusted = 0;

    for (int tr = 0; tr < rows; tr += tile_h) {
        int r_end = tr + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int tc = 0; tc < cols; tc += tile_w) {
            int c_end = tc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = tr; r < r_end; ++r) {
                int *dst_row = dst + r * cols;

                if (r == tr || r == (r_end - 1) || c_end - tc <= 2) {
                    for (int c = tc; c < c_end; ++c) {
                        int r0 = (r > tr) ? (r - 1) : r;
                        int r1 = (r + 1 < r_end) ? (r + 1) : r;
                        int c0 = (c > tc) ? (c - 1) : c;
                        int c1 = (c + 1 < c_end) ? (c + 1) : c;

                        long long sum = 0;
                        int count = 0;
                        for (int rr = r0; rr <= r1; ++rr) {
                            const int *row_ptr = src + rr * cols;
                            for (int cc = c0; cc <= c1; ++cc) {
                                sum += row_ptr[cc];
                                ++count;
                            }
                        }
                        dst_row[c] = (int)(sum / count);
                    }
                    continue;
                }

                {
                    int c = tc;
                    int r0 = r - 1;
                    int r1 = r + 1;

                    long long sum = 0;
                    int count = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = src + rr * cols;
                        for (int cc = c; cc <= c + 1; ++cc) {
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }
                    dst_row[c] = (int)(sum / count);
                }

                {
                    const int *row_m1 = src + (r - 1) * cols;
                    const int *row_0 = src + r * cols;
                    const int *row_p1 = src + (r + 1) * cols;
                    int c = tc + 1;
                    int interior_end = c_end - 1;

                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        vint32m1_t m1_l = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
                        vint32m1_t m1_c = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                        vint32m1_t m1_r = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);

                        vint32m1_t r0_l = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
                        vint32m1_t r0_c = __riscv_vle32_v_i32m1(row_0 + c, vl);
                        vint32m1_t r0_r = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);

                        vint32m1_t p1_l = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
                        vint32m1_t p1_c = __riscv_vle32_v_i32m1(row_p1 + c, vl);
                        vint32m1_t p1_r = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

                        vint32m1_t sumv = __riscv_vadd_vv_i32m1(m1_l, m1_c, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m1_r, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, r0_l, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, r0_c, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, r0_r, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, p1_l, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, p1_c, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, p1_r, vl);

                        vint32m1_t avgv = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), avgv, vl);

                        c += (int)vl;
                    }
                }

                {
                    int c = c_end - 1;
                    int r0 = r - 1;
                    int r1 = r + 1;

                    long long sum = 0;
                    int count = 0;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = src + rr * cols;
                        for (int cc = c - 1; cc <= c; ++cc) {
                            sum += row_ptr[cc];
                            ++count;
                        }
                    }
                    dst_row[c] = (int)(sum / count);
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *row_ptr = dst + r * cols;
        for (int c = 1; c < cols; ++c) {
            if (row_ptr[c] < row_ptr[c - 1]) {
                row_ptr[c] = row_ptr[c - 1];
                ++adjusted;
            }
        }
    }

    return adjusted;
}
