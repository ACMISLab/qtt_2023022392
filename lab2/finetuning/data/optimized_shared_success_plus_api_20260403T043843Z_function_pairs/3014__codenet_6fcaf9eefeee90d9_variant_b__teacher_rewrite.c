/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3014
 * Dataset record id: teacher::codenet_6fcaf9eefeee90d9_variant_b::grounded_direct_v1
 * sample_id: codenet_6fcaf9eefeee90d9_variant_b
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
long long max_row_segment_block_sum(const int *matrix, const char *separator_map, int rows, int cols, char separator)
{
    if (matrix == 0 || separator_map == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long best_sum = 0;
    int has_best = 0;
    int r = 0;

    while (r < rows) {
        int end = cols;

        while (end > 0) {
            while (end > 0 && separator_map[r * cols + end - 1] == separator) {
                end--;
            }
            if (end == 0) {
                break;
            }

            int start = end;
            long long cur_sum = 0;

            while (start > 0 && separator_map[r * cols + start - 1] != separator) {
                int c = start - 1;
                int rr = (r > 0) ? (r - 1) : r;
                int rr_stop = (r + 1 < rows) ? (r + 1) : r;

                while (rr <= rr_stop) {
                    int left = (c > 0) ? (c - 1) : 0;
                    int right = (c + 1 < cols) ? (c + 1) : (cols - 1);
                    int cc = left;

                    while (cc <= right) {
                        cur_sum += (long long)matrix[rr * cols + cc];
                        cc++;
                    }
                    rr++;
                }

                start--;
            }

            if (!has_best || cur_sum > best_sum) {
                best_sum = cur_sum;
                has_best = 1;
            }

            end = start;
        }

        r++;
    }

    return has_best ? best_sum : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_row_segment_block_sum(const int *matrix, const char *separator_map, int rows, int cols, char separator)
{
    if (matrix == 0 || separator_map == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long best_sum = 0;
    int has_best = 0;

    for (int r = 0; r < rows; ++r) {
        int rr_start = (r > 0) ? (r - 1) : r;
        int rr_stop = (r + 1 < rows) ? (r + 1) : r;
        int neighbor_count = rr_stop - rr_start + 1;

        int64_t rowbuf0[cols];
        int64_t rowbuf1[cols];
        int64_t rowbuf2[cols];

        for (int c = 0; c < cols; ++c) {
            rowbuf0[c] = (int64_t)matrix[(rr_start + 0) * cols + c];
        }
        if (neighbor_count > 1) {
            for (int c = 0; c < cols; ++c) {
                rowbuf1[c] = (int64_t)matrix[(rr_start + 1) * cols + c];
            }
        }
        if (neighbor_count > 2) {
            for (int c = 0; c < cols; ++c) {
                rowbuf2[c] = (int64_t)matrix[(rr_start + 2) * cols + c];
            }
        }

        int end = cols;
        int row_off = r * cols;

        while (end > 0) {
            while (end > 0 && separator_map[row_off + end - 1] == separator) {
                --end;
            }
            if (end == 0) {
                break;
            }

            int start = end;
            while (start > 0 && separator_map[row_off + start - 1] != separator) {
                --start;
            }

            int seg_start = start;
            int seg_end = end;
            int len = seg_end - seg_start;
            long long cur_sum = 0;

            for (int n = 0; n < neighbor_count; ++n) {
                const int64_t *rowbuf = (n == 0) ? rowbuf0 : (n == 1 ? rowbuf1 : rowbuf2);

                if (len == 1) {
                    int c0 = seg_start;
                    if (c0 > 0) {
                        cur_sum += rowbuf[c0 - 1];
                    }
                    cur_sum += rowbuf[c0];
                    if (c0 + 1 < cols) {
                        cur_sum += rowbuf[c0 + 1];
                    }
                } else {
                    if (seg_start > 0) {
                        cur_sum += rowbuf[seg_start - 1];
                    }

                    cur_sum += rowbuf[seg_start] + rowbuf[seg_start];
                    cur_sum += rowbuf[seg_end - 1] + rowbuf[seg_end - 1];

                    if (seg_end < cols) {
                        cur_sum += rowbuf[seg_end];
                    }

                    int mid_l = seg_start + 1;
                    int mid_r = seg_end - 2;
                    if (mid_l <= mid_r) {
                        const int64_t *p = rowbuf + mid_l;
                        int remain = mid_r - mid_l + 1;
                        const size_t vlmax = __riscv_vsetvl_e64m1((size_t)remain);
                        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

                        while (remain > 0) {
                            size_t vl = __riscv_vsetvl_e64m1((size_t)remain);
                            vint64m1_t v = __riscv_vle64_v_i64m1(p, vl);
                            vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
                            p += vl;
                            remain -= (int)vl;
                        }

                        (void)__riscv_vsetvl_e64m1(vlmax);
                        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
                        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
                        int64_t mid_sum = 0;
                        (void)__riscv_vsetvl_e64m1(1);
                        __riscv_vse64_v_i64m1(&mid_sum, vred, 1);
                        cur_sum += (long long)mid_sum * 3;
                    }
                }
            }

            if (!has_best || cur_sum > best_sum) {
                best_sum = cur_sum;
                has_best = 1;
            }

            end = start;
        }
    }

    return has_best ? best_sum : 0;
}
