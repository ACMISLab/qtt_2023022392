/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4256
 * Dataset record id: teacher::codenet_a37118755615530e_variant_b::grounded_direct_v1
 * sample_id: codenet_a37118755615530e_variant_b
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
void build_prime_neighbor_map(int rows, int cols, unsigned char *prime_map, int *neighbor_sum)
{
    if (rows <= 0 || cols <= 0 || prime_map == 0 || neighbor_sum == 0) {
        return;
    }

    int total = rows * cols;
    if (total <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            prime_map[base + c] = 1;
            neighbor_sum[base + c] = 0;
        }
    }

    prime_map[0] = 0;
    if (total > 1) {
        prime_map[1] = 0;
    }

    for (int p = 2; (long long)p * p < total; ++p) {
        if (prime_map[p] != 0) {
            int v = p * p;
            while (v < total) {
                int rr = v / cols;
                int cc = v - rr * cols;
                prime_map[rr * cols + cc] = 0;
                v += p;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                int row_base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += prime_map[row_base + cc];
                }
            }

            neighbor_sum[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_neighbor_map(int rows, int cols, unsigned char *prime_map, int *neighbor_sum)
{
    if (rows <= 0 || cols <= 0 || prime_map == 0 || neighbor_sum == 0) {
        return;
    }

    int total = rows * cols;
    if (total <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            prime_map[base + c] = 1;
            neighbor_sum[base + c] = 0;
        }
    }

    prime_map[0] = 0;
    if (total > 1) {
        prime_map[1] = 0;
    }

    for (int p = 2; (long long)p * p < total; ++p) {
        if (prime_map[p] != 0) {
            int v = p * p;
            while (v < total) {
                prime_map[v] = 0;
                v += p;
            }
        }
    }

    int32_t row_buf0[cols];
    int32_t row_buf1[cols];
    int32_t row_buf2[cols];
    int32_t *row_prev = row_buf0;
    int32_t *row_cur = row_buf1;
    int32_t *row_next = row_buf2;

    for (int c = 0; c < cols; ++c) {
        row_cur[c] = (int32_t)prime_map[c];
    }
    if (rows > 1) {
        int base1 = cols;
        for (int c = 0; c < cols; ++c) {
            row_next[c] = (int32_t)prime_map[base1 + c];
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int32_t *row0 = row_cur;
        const int32_t *row1 = 0;
        const int32_t *row2 = 0;

        if (rows > 1) {
            if (r == 0) {
                row1 = row_next;
            } else if (r == rows - 1) {
                row0 = row_prev;
                row1 = row_cur;
            } else {
                row0 = row_prev;
                row1 = row_cur;
                row2 = row_next;
            }
        }

        int out_base = r * cols;

        if (cols == 1) {
            int sum = row0[0];
            if (row1) {
                sum += row1[0];
            }
            if (row2) {
                sum += row2[0];
            }
            neighbor_sum[out_base] = sum;
        } else {
            int sum_left = row0[0] + row0[1];
            int sum_right = row0[cols - 2] + row0[cols - 1];
            if (row1) {
                sum_left += row1[0] + row1[1];
                sum_right += row1[cols - 2] + row1[cols - 1];
            }
            if (row2) {
                sum_left += row2[0] + row2[1];
                sum_right += row2[cols - 2] + row2[cols - 1];
            }
            neighbor_sum[out_base] = sum_left;
            neighbor_sum[out_base + cols - 1] = sum_right;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

                const int32_t *rp = row0;
                vint32m1_t vlft = __riscv_vle32_v_i32m1(rp + c - 1, vl);
                vint32m1_t vctr = __riscv_vle32_v_i32m1(rp + c, vl);
                vint32m1_t vrgt = __riscv_vle32_v_i32m1(rp + c + 1, vl);
                vint32m1_t t = __riscv_vadd_vv_i32m1(vlft, vctr, vl);
                t = __riscv_vadd_vv_i32m1(t, vrgt, vl);
                acc = __riscv_vadd_vv_i32m1(acc, t, vl);

                if (row1) {
                    rp = row1;
                    vlft = __riscv_vle32_v_i32m1(rp + c - 1, vl);
                    vctr = __riscv_vle32_v_i32m1(rp + c, vl);
                    vrgt = __riscv_vle32_v_i32m1(rp + c + 1, vl);
                    t = __riscv_vadd_vv_i32m1(vlft, vctr, vl);
                    t = __riscv_vadd_vv_i32m1(t, vrgt, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, t, vl);
                }

                if (row2) {
                    rp = row2;
                    vlft = __riscv_vle32_v_i32m1(rp + c - 1, vl);
                    vctr = __riscv_vle32_v_i32m1(rp + c, vl);
                    vrgt = __riscv_vle32_v_i32m1(rp + c + 1, vl);
                    t = __riscv_vadd_vv_i32m1(vlft, vctr, vl);
                    t = __riscv_vadd_vv_i32m1(t, vrgt, vl);
                    acc = __riscv_vadd_vv_i32m1(acc, t, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)neighbor_sum + out_base + c, acc, vl);
                c += (int)vl;
            }
        }

        if (r + 1 < rows) {
            int32_t *tmp = row_prev;
            row_prev = row_cur;
            row_cur = row_next;
            row_next = tmp;

            if (r + 2 < rows) {
                int src_base = (r + 2) * cols;
                for (int c = 0; c < cols; ++c) {
                    row_next[c] = (int32_t)prime_map[src_base + c];
                }
            }
        }
    }
}
