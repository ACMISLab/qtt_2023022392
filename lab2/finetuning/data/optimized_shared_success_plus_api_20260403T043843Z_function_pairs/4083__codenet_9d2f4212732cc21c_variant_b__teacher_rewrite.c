/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4083
 * Dataset record id: teacher::codenet_9d2f4212732cc21c_variant_b::grounded_direct_v1
 * sample_id: codenet_9d2f4212732cc21c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
void smooth_matrix_blocked(const int *src, int *dst, int rows, int cols, int tile_rows, int tile_cols)
{
    int tr, tc, r, c, rr, cc;
    if (rows <= 0 || cols <= 0 || tile_rows <= 0 || tile_cols <= 0) {
        return;
    }
    for (tr = 0; tr < rows; tr += tile_rows) {
        int r_limit = tr + tile_rows;
        if (r_limit > rows) r_limit = rows;
        for (tc = 0; tc < cols; tc += tile_cols) {
            int c_limit = tc + tile_cols;
            if (c_limit > cols) c_limit = cols;
            for (r = tr; r < r_limit; ++r) {
                for (c = tc; c < c_limit; ++c) {
                    int sum = 0;
                    int n = 0;
                    for (rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) continue;
                        for (cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) continue;
                            sum += *(src + rr * cols + cc);
                            ++n;
                        }
                    }
                    dst[r * cols + c] = sum / n;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_blocked(const int *src, int *dst, int rows, int cols, int tile_rows, int tile_cols)
{
    int tr, tc, r, c, rr, cc;
    if (rows <= 0 || cols <= 0 || tile_rows <= 0 || tile_cols <= 0) {
        return;
    }

    for (tr = 0; tr < rows; tr += tile_rows) {
        int r_limit = tr + tile_rows;
        if (r_limit > rows) r_limit = rows;

        for (tc = 0; tc < cols; tc += tile_cols) {
            int c_limit = tc + tile_cols;
            if (c_limit > cols) c_limit = cols;

            for (r = tr; r < r_limit; ++r) {
                int row_base = r * cols;

                if (r > 0 && r < rows - 1) {
                    int vec_start = tc < 1 ? 1 : tc;
                    int vec_end = c_limit > (cols - 1) ? (cols - 1) : c_limit;

                    for (c = tc; c < vec_start; ++c) {
                        int sum = 0;
                        int n = 0;
                        for (rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < 0 || rr >= rows) continue;
                            for (cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc < 0 || cc >= cols) continue;
                                sum += src[rr * cols + cc];
                                ++n;
                            }
                        }
                        dst[row_base + c] = sum / n;
                    }

                    c = vec_start;
                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                        int top = (r - 1) * cols + c;
                        int mid = r * cols + c;
                        int bot = (r + 1) * cols + c;

                        vint32m1_t t0 = __riscv_vle32_v_i32m1(src + top - 1, vl);
                        vint32m1_t t1 = __riscv_vle32_v_i32m1(src + top, vl);
                        vint32m1_t t2 = __riscv_vle32_v_i32m1(src + top + 1, vl);
                        vint32m1_t m0 = __riscv_vle32_v_i32m1(src + mid - 1, vl);
                        vint32m1_t m1 = __riscv_vle32_v_i32m1(src + mid, vl);
                        vint32m1_t m2 = __riscv_vle32_v_i32m1(src + mid + 1, vl);
                        vint32m1_t b0 = __riscv_vle32_v_i32m1(src + bot - 1, vl);
                        vint32m1_t b1 = __riscv_vle32_v_i32m1(src + bot, vl);
                        vint32m1_t b2 = __riscv_vle32_v_i32m1(src + bot + 1, vl);

                        vint32m1_t sumv = __riscv_vadd_vv_i32m1(t0, t1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, t2, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m0, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m2, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b0, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b2, vl);

                        vint32m1_t q = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
                        __riscv_vse32_v_i32m1(dst + mid, q, vl);

                        c += (int)vl;
                    }

                    for (; c < c_limit; ++c) {
                        int sum = 0;
                        int n = 0;
                        for (rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < 0 || rr >= rows) continue;
                            for (cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc < 0 || cc >= cols) continue;
                                sum += src[rr * cols + cc];
                                ++n;
                            }
                        }
                        dst[row_base + c] = sum / n;
                    }
                } else {
                    for (c = tc; c < c_limit; ++c) {
                        int sum = 0;
                        int n = 0;
                        for (rr = r - 1; rr <= r + 1; ++rr) {
                            if (rr < 0 || rr >= rows) continue;
                            for (cc = c - 1; cc <= c + 1; ++cc) {
                                if (cc < 0 || cc >= cols) continue;
                                sum += src[rr * cols + cc];
                                ++n;
                            }
                        }
                        dst[row_base + c] = sum / n;
                    }
                }
            }
        }
    }
}
