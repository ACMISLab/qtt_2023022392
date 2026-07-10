/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2454
 * Dataset record id: teacher::codenet_591f594626479b60_variant_b::grounded_direct_v1
 * sample_id: codenet_591f594626479b60_variant_b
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
void init_chain_and_neighborhood_average(int rows, int cols, const int src[rows][cols], int next_pos[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            next_pos[r][c] = (idx + 1 < total) ? (idx + 1) : -1;
        }
    }

    const int tile = 8;
    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int cnt = 0;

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
                            sum += src[rr][cc];
                            ++cnt;
                        }
                    }

                    dst[r][c] = sum / cnt;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_chain_and_neighborhood_average(int rows, int cols, const int src[rows][cols], int next_pos[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            next_pos[r][c] = (idx + 1 < total) ? (idx + 1) : -1;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int cnt = 0;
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
                        sum += src[rr][cc];
                        ++cnt;
                    }
                }
                dst[r][c] = sum / cnt;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int sum_top = 0, cnt_top = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum_top += src[rr][cc];
                ++cnt_top;
            }
        }
        dst[0][c] = sum_top / cnt_top;

        int sum_bot = 0, cnt_bot = 0;
        int rb = rows - 1;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = rb + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum_bot += src[rr][cc];
                ++cnt_bot;
            }
        }
        dst[rb][c] = sum_bot / cnt_bot;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int sum_l = 0, cnt_l = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum_l += src[rr][cc];
                ++cnt_l;
            }
        }
        dst[r][0] = sum_l / cnt_l;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)&src[r - 1][c - 1], vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)&src[r - 1][c], vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)&src[r - 1][c + 1], vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c - 1], vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c], vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c + 1], vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1((const int32_t *)&src[r + 1][c - 1], vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1((const int32_t *)&src[r + 1][c], vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1((const int32_t *)&src[r + 1][c + 1], vl);

            vint32m1_t s = __riscv_vadd_vv_i32m1(a0, a1, vl);
            s = __riscv_vadd_vv_i32m1(s, a2, vl);
            s = __riscv_vadd_vv_i32m1(s, b0, vl);
            s = __riscv_vadd_vv_i32m1(s, b1, vl);
            s = __riscv_vadd_vv_i32m1(s, b2, vl);
            s = __riscv_vadd_vv_i32m1(s, d0, vl);
            s = __riscv_vadd_vv_i32m1(s, d1, vl);
            s = __riscv_vadd_vv_i32m1(s, d2, vl);

            vint32m1_t q = __riscv_vdiv_vx_i32m1(s, 9, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], q, vl);

            c += (int)vl;
        }

        int sum_r = 0, cnt_r = 0;
        int cr = cols - 1;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = cr + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum_r += src[rr][cc];
                ++cnt_r;
            }
        }
        dst[r][cr] = sum_r / cnt_r;
    }
}
