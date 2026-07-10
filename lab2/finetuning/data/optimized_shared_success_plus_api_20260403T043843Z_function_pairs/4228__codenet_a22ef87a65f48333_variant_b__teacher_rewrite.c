/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4228
 * Dataset record id: teacher::codenet_a22ef87a65f48333_variant_b::grounded_direct_v1
 * sample_id: codenet_a22ef87a65f48333_variant_b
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
void rowwise_ranked_square_boxsum(const int *src, int rows, int cols, long long *ranked_sq, long long *box_sum)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *in_row = src + r * cols;
        long long *out_row = ranked_sq + r * cols;
        int left = 0;
        int right = cols - 1;

        for (int k = cols - 1; k >= 0; --k) {
            long long lv = in_row[left];
            long long rv = in_row[right];
            long long la = (lv < 0) ? -lv : lv;
            long long ra = (rv < 0) ? -rv : rv;

            if (la > ra) {
                out_row[k] = lv * lv;
                ++left;
            } else {
                out_row[k] = rv * rv;
                --right;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const long long *row_ptr = ranked_sq + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                }
            }

            box_sum[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rowwise_ranked_square_boxsum(const int *src, int rows, int cols, long long *ranked_sq, long long *box_sum)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *in_row = src + r * cols;
        long long *out_row = ranked_sq + r * cols;
        int left = 0;
        int right = cols - 1;

        for (int k = cols - 1; k >= 0; --k) {
            long long lv = (long long)in_row[left];
            long long rv = (long long)in_row[right];
            long long la = (lv < 0) ? -lv : lv;
            long long ra = (rv < 0) ? -rv : rv;

            if (la > ra) {
                out_row[k] = lv * lv;
                ++left;
            } else {
                out_row[k] = rv * rv;
                --right;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                long long sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const long long *row_ptr = ranked_sq + rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += row_ptr[cc];
                    }
                }
                box_sum[r * cols + c] = sum;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                long long sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const long long *row_ptr = ranked_sq + rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += row_ptr[cc];
                    }
                }
                box_sum[r * cols + c] = sum;
            }
            continue;
        }

        {
            int c = 0;
            long long sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                const long long *row_ptr = ranked_sq + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                }
            }
            box_sum[r * cols + c] = sum;
        }

        const int64_t *top = (const int64_t *)(ranked_sq + (r - 1) * cols);
        const int64_t *mid = (const int64_t *)(ranked_sq + r * cols);
        const int64_t *bot = (const int64_t *)(ranked_sq + (r + 1) * cols);
        int64_t *out = (int64_t *)(box_sum + r * cols);

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - c));

            vint64m1_t t0 = __riscv_vle64_v_i64m1(top + c - 1, vl);
            vint64m1_t t1 = __riscv_vle64_v_i64m1(top + c, vl);
            vint64m1_t t2 = __riscv_vle64_v_i64m1(top + c + 1, vl);

            vint64m1_t m0 = __riscv_vle64_v_i64m1(mid + c - 1, vl);
            vint64m1_t m1 = __riscv_vle64_v_i64m1(mid + c, vl);
            vint64m1_t m2 = __riscv_vle64_v_i64m1(mid + c + 1, vl);

            vint64m1_t b0 = __riscv_vle64_v_i64m1(bot + c - 1, vl);
            vint64m1_t b1 = __riscv_vle64_v_i64m1(bot + c, vl);
            vint64m1_t b2 = __riscv_vle64_v_i64m1(bot + c + 1, vl);

            vint64m1_t sumv = __riscv_vadd_vv_i64m1(t0, t1, vl);
            sumv = __riscv_vadd_vv_i64m1(sumv, t2, vl);
            sumv = __riscv_vadd_vv_i64m1(sumv, m0, vl);
            sumv = __riscv_vadd_vv_i64m1(sumv, m1, vl);
            sumv = __riscv_vadd_vv_i64m1(sumv, m2, vl);
            sumv = __riscv_vadd_vv_i64m1(sumv, b0, vl);
            sumv = __riscv_vadd_vv_i64m1(sumv, b1, vl);
            sumv = __riscv_vadd_vv_i64m1(sumv, b2, vl);

            __riscv_vse64_v_i64m1(out + c, sumv, vl);
            c += (int)vl;
        }

        {
            int c_right = cols - 1;
            long long sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                const long long *row_ptr = ranked_sq + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_right + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                }
            }
            box_sum[r * cols + c_right] = sum;
        }
    }
}
