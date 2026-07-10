/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7299
 * Dataset record id: teacher::codenet_b0207bcc1362e324_variant_b::grounded_direct_v1
 * sample_id: codenet_b0207bcc1362e324_variant_b
 * split: test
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
int sieve_neighbor_prime_score(int rows, int cols, unsigned char *composite_map, int *score_map)
{
    if (rows <= 0 || cols <= 0 || composite_map == 0 || score_map == 0) {
        return 0;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        composite_map[idx] = 0;
        score_map[idx] = 0;
    }

    for (int i = 2; i < total; ++i) {
        for (int j = 2; j <= total / i; ++j) {
            int mark = i * j;
            if (mark < total) {
                composite_map[mark] = 1;
            }
        }
    }

    int prime_like_cells = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int center = r * cols + c;
            if (center >= 2 && composite_map[center] == 0) {
                prime_like_cells += 1;
            }

            int local_sum = 0;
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
                    int neighbor = rr * cols + cc;
                    if (neighbor >= 2 && composite_map[neighbor] == 0) {
                        local_sum += 1;
                    }
                }
            }
            score_map[center] = local_sum;
        }
    }

    return prime_like_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_neighbor_prime_score(int rows, int cols, unsigned char *composite_map, int *score_map)
{
    if (rows <= 0 || cols <= 0 || composite_map == 0 || score_map == 0) {
        return 0;
    }

    int total = rows * cols;
    unsigned char *restrict composite = composite_map;
    int *restrict scores = score_map;

    for (int idx = 0; idx < total; ++idx) {
        composite[idx] = 0;
    }

    for (int i = 2; i < total; ++i) {
        for (int j = 2; j <= total / i; ++j) {
            int mark = i * j;
            if (mark < total) {
                composite[mark] = 1;
            }
        }
    }

    int row_buf0[cols];
    int row_buf1[cols];
    int row_buf2[cols];
    int *prev_flags = row_buf0;
    int *cur_flags = row_buf1;
    int *next_flags = row_buf2;

    for (int c = 0; c < cols; ++c) {
        prev_flags[c] = 0;
    }

    {
        int base = 0;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            cur_flags[c] = (idx >= 2 && composite[idx] == 0) ? 1 : 0;
        }
    }

    if (rows > 1) {
        int base = cols;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            next_flags[c] = (idx >= 2 && composite[idx] == 0) ? 1 : 0;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next_flags[c] = 0;
        }
    }

    int prime_like_cells = 0;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        for (int c = 0; c < cols; ++c) {
            prime_like_cells += cur_flags[c];
        }

        if (cols == 1) {
            scores[row_base] = prev_flags[0] + cur_flags[0] + next_flags[0];
        } else {
            scores[row_base] =
                prev_flags[0] + prev_flags[1] +
                cur_flags[0] + cur_flags[1] +
                next_flags[0] + next_flags[1];

            if (cols > 2) {
                int c = 1;
                int remaining = cols - 2;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    const int32_t *p = (const int32_t *)(prev_flags + (c - 1));
                    const int32_t *q = (const int32_t *)(cur_flags + (c - 1));
                    const int32_t *n = (const int32_t *)(next_flags + (c - 1));

                    vint32m1_t p0 = __riscv_vle32_v_i32m1(p, vl);
                    vint32m1_t p1 = __riscv_vle32_v_i32m1(p + 1, vl);
                    vint32m1_t p2 = __riscv_vle32_v_i32m1(p + 2, vl);

                    vint32m1_t q0 = __riscv_vle32_v_i32m1(q, vl);
                    vint32m1_t q1 = __riscv_vle32_v_i32m1(q + 1, vl);
                    vint32m1_t q2 = __riscv_vle32_v_i32m1(q + 2, vl);

                    vint32m1_t n0 = __riscv_vle32_v_i32m1(n, vl);
                    vint32m1_t n1 = __riscv_vle32_v_i32m1(n + 1, vl);
                    vint32m1_t n2 = __riscv_vle32_v_i32m1(n + 2, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, q0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, q1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, q2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(scores + row_base + c), sum, vl);

                    c += (int)vl;
                    remaining -= (int)vl;
                }
            }

            {
                int last = cols - 1;
                scores[row_base + last] =
                    prev_flags[last - 1] + prev_flags[last] +
                    cur_flags[last - 1] + cur_flags[last] +
                    next_flags[last - 1] + next_flags[last];
            }
        }

        {
            int *tmp = prev_flags;
            prev_flags = cur_flags;
            cur_flags = next_flags;
            next_flags = tmp;
        }

        if (r + 2 < rows) {
            int base = (r + 2) * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = base + c;
                next_flags[c] = (idx >= 2 && composite[idx] == 0) ? 1 : 0;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                next_flags[c] = 0;
            }
        }
    }

    return prime_like_cells;
}
