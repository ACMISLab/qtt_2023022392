/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5105
 * Dataset record id: teacher::codenet_c8528b2e180c2002_variant_b::grounded_direct_v1
 * sample_id: codenet_c8528b2e180c2002_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void masked_neighbor_sum_sieve(const int *src, int rows, int cols, unsigned char *mark, int *dst) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        mark[i] = 0;
    }
    if (total > 0) {
        mark[0] = 1;
    }
    if (total > 1) {
        mark[1] = 1;
    }

    for (int i = 2; i < total; ++i) {
        if (mark[i]) {
            continue;
        }
        int limit = (total - 1) / i;
        for (int j = 2; j <= limit; ++j) {
            mark[i * j] = 1;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int idx = row_base + cc;
                    if (!mark[idx]) {
                        sum += src[idx];
                    }
                }
            }
            dst[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void masked_neighbor_sum_sieve(const int *src, int rows, int cols, unsigned char *mark, int *dst)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        mark[i] = 0;
    }
    if (total > 0) {
        mark[0] = 1;
    }
    if (total > 1) {
        mark[1] = 1;
    }

    for (int i = 2; i < total; ++i) {
        if (mark[i]) {
            continue;
        }
        int limit = (total - 1) / i;
        for (int j = 2; j <= limit; ++j) {
            mark[i * j] = 1;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int idx = row_base + cc;
                        if (!mark[idx]) {
                            sum += src[idx];
                        }
                    }
                }
                dst[r * cols + c] = sum;
            }
        }
        return;
    }

    const int last_col = cols - 1;

    for (int c = 0; c < cols; ++c) {
        int sum = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            int row_base = rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int idx = row_base + cc;
                if (!mark[idx]) {
                    sum += src[idx];
                }
            }
        }
        dst[c] = sum;
    }

    int prev_row[cols];
    int curr_row[cols];
    int next_row[cols];
    int *prev = prev_row;
    int *curr = curr_row;
    int *next = next_row;

    for (int c = 0; c < cols; ++c) {
        prev[c] = mark[c] ? 0 : src[c];
        curr[c] = mark[cols + c] ? 0 : src[cols + c];
        next[c] = mark[2 * cols + c] ? 0 : src[2 * cols + c];
    }

    for (int r = 1; r < rows - 1; ++r) {
        int out_base = r * cols;
        dst[out_base] = prev[0] + prev[1] + curr[0] + curr[1] + next[0] + next[1];

        int c = 1;
        while (c < last_col) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(last_col - c));

            vint32m1_t p0 = __riscv_vle32_v_i32m1(prev + c - 1, vl);
            vint32m1_t p1 = __riscv_vle32_v_i32m1(prev + c, vl);
            vint32m1_t p2 = __riscv_vle32_v_i32m1(prev + c + 1, vl);

            vint32m1_t q0 = __riscv_vle32_v_i32m1(curr + c - 1, vl);
            vint32m1_t q1 = __riscv_vle32_v_i32m1(curr + c, vl);
            vint32m1_t q2 = __riscv_vle32_v_i32m1(curr + c + 1, vl);

            vint32m1_t s0 = __riscv_vle32_v_i32m1(next + c - 1, vl);
            vint32m1_t s1 = __riscv_vle32_v_i32m1(next + c, vl);
            vint32m1_t s2 = __riscv_vle32_v_i32m1(next + c + 1, vl);

            vint32m1_t row0 = __riscv_vadd_vv_i32m1(p0, p1, vl);
            row0 = __riscv_vadd_vv_i32m1(row0, p2, vl);

            vint32m1_t row1 = __riscv_vadd_vv_i32m1(q0, q1, vl);
            row1 = __riscv_vadd_vv_i32m1(row1, q2, vl);

            vint32m1_t row2 = __riscv_vadd_vv_i32m1(s0, s1, vl);
            row2 = __riscv_vadd_vv_i32m1(row2, s2, vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(row0, row1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, row2, vl);

            __riscv_vse32_v_i32m1(dst + out_base + c, sumv, vl);
            c += (int)vl;
        }

        dst[out_base + last_col] = prev[last_col - 1] + prev[last_col] + curr[last_col - 1] + curr[last_col] + next[last_col - 1] + next[last_col];

        if (r + 1 < rows - 1) {
            int *tmp = prev;
            prev = curr;
            curr = next;
            next = tmp;

            int fill_base = (r + 2) * cols;
            for (int k = 0; k < cols; ++k) {
                int idx = fill_base + k;
                next[k] = mark[idx] ? 0 : src[idx];
            }
        }
    }

    int last_row = rows - 1;
    int last_base = last_row * cols;
    for (int c = 0; c < cols; ++c) {
        int sum = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = last_row + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            int row_base = rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int idx = row_base + cc;
                if (!mark[idx]) {
                    sum += src[idx];
                }
            }
        }
        dst[last_base + c] = sum;
    }
}
