/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4054
 * Dataset record id: teacher::codenet_9c1c2ac2f8dafb6e_variant_b::grounded_direct_v1
 * sample_id: codenet_9c1c2ac2f8dafb6e_variant_b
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
int smooth_sort_rows(const int *src, int rows, int cols, int radius, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            int count = 0;
            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -radius; dc <= radius; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += src[rr * cols + cc];
                    ++count;
                }
            }
            dst[r * cols + c] = (count > 0) ? (acc / count) : src[r * cols + c];
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *row = dst + r * cols;
        for (int i = 1; i < cols; ++i) {
            int key = row[i];
            int j = i - 1;
            while (j >= 0 && row[j] > key) {
                row[j + 1] = row[j];
                --j;
            }
            row[j + 1] = key;
        }
    }

    int disorder = 0;
    for (int r = 0; r < rows; ++r) {
        int *row = dst + r * cols;
        for (int c = 0; c + 1 < cols; ++c) {
            if (row[c] > row[c + 1]) {
                ++disorder;
            }
        }
    }

    return disorder;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_sort_rows(const int *src, int rows, int cols, int radius, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int r_low = r - radius;
        if (r_low < 0) {
            r_low = 0;
        }
        int r_high = r + radius;
        if (r_high >= rows) {
            r_high = rows - 1;
        }

        int c_left_end = radius;
        if (c_left_end > cols) {
            c_left_end = cols;
        }
        int c_right_begin = cols - radius;
        if (c_right_begin < 0) {
            c_right_begin = 0;
        }

        for (int c = 0; c < c_left_end; ++c) {
            int c_low = c - radius;
            if (c_low < 0) {
                c_low = 0;
            }
            int c_high = c + radius;
            if (c_high >= cols) {
                c_high = cols - 1;
            }

            int acc = 0;
            int count = 0;
            for (int rr = r_low; rr <= r_high; ++rr) {
                const int *row_ptr = src + rr * cols;
                for (int cc = c_low; cc <= c_high; ++cc) {
                    acc += row_ptr[cc];
                    ++count;
                }
            }
            dst[r * cols + c] = (count > 0) ? (acc / count) : src[r * cols + c];
        }

        int c = c_left_end;
        int interior_end = c_right_begin;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            int count = 0;

            for (int rr = r_low; rr <= r_high; ++rr) {
                const int *base = src + rr * cols + c;
                for (int dc = -radius; dc <= radius; ++dc) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(base + dc, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    ++count;
                }
            }

            vint32m1_t vout = __riscv_vdiv_vx_i32m1(vacc, count, vl);
            __riscv_vse32_v_i32m1(dst + r * cols + c, vout, vl);

            c += (int)vl;
        }

        for (int cc = c_right_begin; cc < cols; ++cc) {
            int c_low = cc - radius;
            if (c_low < 0) {
                c_low = 0;
            }
            int c_high = cc + radius;
            if (c_high >= cols) {
                c_high = cols - 1;
            }

            int acc = 0;
            int count = 0;
            for (int rr = r_low; rr <= r_high; ++rr) {
                const int *row_ptr = src + rr * cols;
                for (int ccc = c_low; ccc <= c_high; ++ccc) {
                    acc += row_ptr[ccc];
                    ++count;
                }
            }
            dst[r * cols + cc] = (count > 0) ? (acc / count) : src[r * cols + cc];
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *row = dst + r * cols;
        for (int i = 1; i < cols; ++i) {
            int key = row[i];
            int j = i - 1;
            while (j >= 0 && row[j] > key) {
                row[j + 1] = row[j];
                --j;
            }
            row[j + 1] = key;
        }
    }

    int disorder = 0;
    for (int r = 0; r < rows; ++r) {
        int *row = dst + r * cols;
        for (int c = 0; c + 1 < cols; ++c) {
            if (row[c] > row[c + 1]) {
                ++disorder;
            }
        }
    }

    return disorder;
}
