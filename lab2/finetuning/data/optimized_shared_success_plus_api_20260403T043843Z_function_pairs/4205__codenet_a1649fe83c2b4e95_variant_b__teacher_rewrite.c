/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4205
 * Dataset record id: teacher::codenet_a1649fe83c2b4e95_variant_b::grounded_direct_v1
 * sample_id: codenet_a1649fe83c2b4e95_variant_b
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
int rowwise_sort_and_tile_boxfilter(int *matrix, int rows, int cols, int stride,
                                    int *filtered, int filtered_stride) {
    if (matrix == 0 || filtered == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (stride < cols || filtered_stride < cols) {
        return -1;
    }

    int violations = 0;

    for (int r = 0; r < rows; ++r) {
        int *row = matrix + r * stride;

        for (int pass = 0; pass < cols; ++pass) {
            int start = pass & 1;
            for (int c = start; c + 1 < cols; c += 2) {
                if (row[c] > row[c + 1]) {
                    int tmp = row[c];
                    row[c] = row[c + 1];
                    row[c + 1] = tmp;
                }
            }
        }

        for (int c = 0; c + 1 < cols; ++c) {
            if (row[c] > row[c + 1]) {
                ++violations;
            }
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_limit = br + 2;
        if (r_limit > rows) {
            r_limit = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_limit = bc + 2;
            if (c_limit > cols) {
                c_limit = cols;
            }

            for (int r = br; r < r_limit; ++r) {
                for (int c = bc; c < c_limit; ++c) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    int count = 0;

                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *src_row = matrix + rr * stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += src_row[cc];
                            ++count;
                        }
                    }

                    filtered[r * filtered_stride + c] = sum / count;
                }
            }
        }
    }

    return violations;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rowwise_sort_and_tile_boxfilter(int *matrix, int rows, int cols, int stride, int *filtered, int filtered_stride)
{
    if (matrix == 0 || filtered == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (stride < cols || filtered_stride < cols) {
        return -1;
    }

    int violations = 0;

    for (int r = 0; r < rows; ++r) {
        int *row = matrix + r * stride;

        for (int pass = 0; pass < cols; ++pass) {
            int start = pass & 1;
            for (int c = start; c + 1 < cols; c += 2) {
                if (row[c] > row[c + 1]) {
                    int tmp = row[c];
                    row[c] = row[c + 1];
                    row[c + 1] = tmp;
                }
            }
        }

        for (int c = 0; c + 1 < cols; ++c) {
            if (row[c] > row[c + 1]) {
                ++violations;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *dst_row = filtered + r * filtered_stride;

        if (cols == 1) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int sum = 0;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *src_row = matrix + rr * stride;
                sum += src_row[0];
                ++count;
            }
            dst_row[0] = sum / count;
            continue;
        }

        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                int sum = 0;
                int count = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *src_row = matrix + rr * stride;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += src_row[cc];
                        ++count;
                    }
                }
                dst_row[c] = sum / count;
            }
            continue;
        }

        {
            int c = 0;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = 0;
            int c1 = 1;
            int sum = 0;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *src_row = matrix + rr * stride;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += src_row[cc];
                    ++count;
                }
            }
            dst_row[c] = sum / count;
        }

        {
            const int *row_m1 = matrix + (r - 1) * stride;
            const int *row_0 = matrix + r * stride;
            const int *row_p1 = matrix + (r + 1) * stride;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t t0 = __riscv_vle32_v_i32m1(row_m1 + (c - 1), vl);
                vint32m1_t t1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                vint32m1_t t2 = __riscv_vle32_v_i32m1(row_m1 + (c + 1), vl);

                vint32m1_t m0 = __riscv_vle32_v_i32m1(row_0 + (c - 1), vl);
                vint32m1_t m1 = __riscv_vle32_v_i32m1(row_0 + c, vl);
                vint32m1_t m2 = __riscv_vle32_v_i32m1(row_0 + (c + 1), vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1(row_p1 + (c - 1), vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(row_p1 + (c + 1), vl);

                vint32m1_t sumv = __riscv_vadd_vv_i32m1(t0, t1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, t2, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, m0, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, m1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, m2, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, b0, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, b1, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, b2, vl);

                __riscv_vse32_v_i32m1(dst_row + c, __riscv_vdiv_vx_i32m1(sumv, 9, vl), vl);

                c += (int)vl;
            }
        }

        {
            int c = cols - 1;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = c - 1;
            int c1 = c;
            int sum = 0;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *src_row = matrix + rr * stride;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += src_row[cc];
                    ++count;
                }
            }
            dst_row[c] = sum / count;
        }
    }

    return violations;
}
