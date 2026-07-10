/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1151
 * Dataset record id: teacher::codenet_28bed4456e70d555_variant_b::grounded_direct_v1
 * sample_id: codenet_28bed4456e70d555_variant_b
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
void smooth_and_block_sort(const int *src, int *dst, int rows, int cols, int block_cols) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_cols <= 0) {
        block_cols = cols;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        for (int c = 0; c < cols; ++c) {
            long sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int nbase = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[nbase + cc];
                    ++count;
                }
            }

            dst[row_base + c] = (int)(sum / count);
        }

        for (int block_start = 0; block_start < cols; block_start += block_cols) {
            int block_end = block_start + block_cols;
            if (block_end > cols) {
                block_end = cols;
            }

            for (int i = block_start + 1; i < block_end; ++i) {
                int key = dst[row_base + i];
                int j = i - 1;

                while (j >= block_start && dst[row_base + j] > key) {
                    dst[row_base + j + 1] = dst[row_base + j];
                    --j;
                }

                dst[row_base + j + 1] = key;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_and_block_sort(const int *src, int *dst, int rows, int cols, int block_cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_cols <= 0) {
        block_cols = cols;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                long sum = 0;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int nbase = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src[nbase + cc];
                        ++count;
                    }
                }

                dst[row_base + c] = (int)(sum / count);
            }
        } else {
            {
                int c = 0;
                long sum = 0;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    int nbase = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src[nbase + cc];
                        ++count;
                    }
                }

                dst[row_base + c] = (int)(sum / count);
            }

            int remaining = cols - 2;
            const int *top = src + (r - 1) * cols + 1;
            const int *mid = src + r * cols + 1;
            const int *bot = src + (r + 1) * cols + 1;
            int *out = dst + row_base + 1;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t t0 = __riscv_vle32_v_i32m1(top - 1, vl);
                vint32m1_t t1 = __riscv_vle32_v_i32m1(top, vl);
                vint32m1_t t2 = __riscv_vle32_v_i32m1(top + 1, vl);
                vint32m1_t m0 = __riscv_vle32_v_i32m1(mid - 1, vl);
                vint32m1_t m1 = __riscv_vle32_v_i32m1(mid, vl);
                vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + 1, vl);
                vint32m1_t b0 = __riscv_vle32_v_i32m1(bot - 1, vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(bot, vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + 1, vl);

                vint64m2_t sum = __riscv_vmv_v_x_i64m2(0, vl);
                sum = __riscv_vwadd_wv_i64m2(sum, t0, vl);
                sum = __riscv_vwadd_wv_i64m2(sum, t1, vl);
                sum = __riscv_vwadd_wv_i64m2(sum, t2, vl);
                sum = __riscv_vwadd_wv_i64m2(sum, m0, vl);
                sum = __riscv_vwadd_wv_i64m2(sum, m1, vl);
                sum = __riscv_vwadd_wv_i64m2(sum, m2, vl);
                sum = __riscv_vwadd_wv_i64m2(sum, b0, vl);
                sum = __riscv_vwadd_wv_i64m2(sum, b1, vl);
                sum = __riscv_vwadd_wv_i64m2(sum, b2, vl);

                vint64m2_t avg64 = __riscv_vdiv_vx_i64m2(sum, (int64_t)9, vl);
                vint32m1_t avg32 = __riscv_vnsra_wx_i32m1(avg64, 0, vl);
                __riscv_vse32_v_i32m1(out, avg32, vl);

                top += vl;
                mid += vl;
                bot += vl;
                out += vl;
                remaining -= (int)vl;
            }

            {
                int c = cols - 1;
                long sum = 0;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    int nbase = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += src[nbase + cc];
                        ++count;
                    }
                }

                dst[row_base + c] = (int)(sum / count);
            }
        }

        for (int block_start = 0; block_start < cols; block_start += block_cols) {
            int block_end = block_start + block_cols;
            if (block_end > cols) {
                block_end = cols;
            }

            for (int i = block_start + 1; i < block_end; ++i) {
                int key = dst[row_base + i];
                int j = i - 1;

                while (j >= block_start && dst[row_base + j] > key) {
                    dst[row_base + j + 1] = dst[row_base + j];
                    --j;
                }

                dst[row_base + j + 1] = key;
            }
        }
    }
}
