/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4370
 * Dataset record id: teacher::codenet_a83d46901d763a09_variant_b::grounded_direct_v1
 * sample_id: codenet_a83d46901d763a09_variant_b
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
int matrix_prime_neighborhood_sum(const int *matrix, int rows, int cols, int in_stride,
                                  int *result, int out_stride,
                                  unsigned char *is_prime, int maxn)
{
    int total_prime_cells = 0;

    for (int i = 0; i <= maxn; ++i) {
        is_prime[i] = 1;
    }
    if (maxn >= 0) {
        is_prime[0] = 0;
    }
    if (maxn >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= maxn / p; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j <= maxn; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int neighborhood_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                const int *row_ptr = matrix + rr * in_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = row_ptr[cc];
                    if (v >= 0 && v <= maxn && is_prime[v]) {
                        neighborhood_sum += v;
                    }
                }
            }

            result[r * out_stride + c] = neighborhood_sum;

            int center = matrix[r * in_stride + c];
            if (center >= 0 && center <= maxn && is_prime[center]) {
                total_prime_cells += 1;
            }
        }
    }

    return total_prime_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_prime_neighborhood_sum(const int *matrix, int rows, int cols, int in_stride, int *result, int out_stride, unsigned char *is_prime, int maxn)
{
    int total_prime_cells = 0;

    for (int i = 0; i <= maxn; ++i) {
        is_prime[i] = 1;
    }
    if (maxn >= 0) {
        is_prime[0] = 0;
    }
    if (maxn >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= maxn / p; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j <= maxn; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int row_prev_buf[cols];
    int row_cur_buf[cols];
    int row_next_buf[cols];

    int *prev = row_prev_buf;
    int *cur = row_cur_buf;
    int *next = row_next_buf;

    for (int c = 0; c < cols; ++c) {
        prev[c] = 0;
    }

    const int *row0 = matrix;
    for (int c = 0; c < cols; ++c) {
        int v = row0[c];
        if (v >= 0 && v <= maxn && is_prime[v]) {
            cur[c] = v;
            total_prime_cells += 1;
        } else {
            cur[c] = 0;
        }
    }

    if (rows > 1) {
        const int *row1 = matrix + in_stride;
        for (int c = 0; c < cols; ++c) {
            int v = row1[c];
            if (v >= 0 && v <= maxn && is_prime[v]) {
                next[c] = v;
                total_prime_cells += 1;
            } else {
                next[c] = 0;
            }
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = result + r * out_stride;

        if (cols == 1) {
            out_row[0] = prev[0] + cur[0] + next[0];
        } else {
            out_row[0] = prev[0] + cur[0] + next[0] + prev[1] + cur[1] + next[1];

            int c = 1;
            while (c < cols - 1) {
                size_t avl = (size_t)((cols - 1) - c);
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vint32m1_t p0 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c - 1), vl);
                vint32m1_t p1 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c), vl);
                vint32m1_t p2 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c + 1), vl);

                vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)(cur + c - 1), vl);
                vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)(cur + c), vl);
                vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)(cur + c + 1), vl);

                vint32m1_t n0 = __riscv_vle32_v_i32m1((const int32_t *)(next + c - 1), vl);
                vint32m1_t n1 = __riscv_vle32_v_i32m1((const int32_t *)(next + c), vl);
                vint32m1_t n2 = __riscv_vle32_v_i32m1((const int32_t *)(next + c + 1), vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), sum, vl);
                c += (int)vl;
            }

            int last = cols - 1;
            out_row[last] = prev[last] + cur[last] + next[last]
                          + prev[last - 1] + cur[last - 1] + next[last - 1];
        }

        if (r + 1 < rows) {
            int *tmp = prev;
            prev = cur;
            cur = next;
            next = tmp;

            if (r + 2 < rows) {
                const int *src = matrix + (r + 2) * in_stride;
                for (int c = 0; c < cols; ++c) {
                    int v = src[c];
                    if (v >= 0 && v <= maxn && is_prime[v]) {
                        next[c] = v;
                        total_prime_cells += 1;
                    } else {
                        next[c] = 0;
                    }
                }
            } else {
                for (int c = 0; c < cols; ++c) {
                    next[c] = 0;
                }
            }
        }
    }

    return total_prime_cells;
}
