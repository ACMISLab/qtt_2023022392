/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1819
 * Dataset record id: teacher::codenet_41659505cbe1f26f_variant_b::grounded_direct_v1
 * sample_id: codenet_41659505cbe1f26f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void sieve_weighted_neighborhood_sum(const int *grid, int rows, int cols, int limit, unsigned char *isprime, int *out) {
    if (!grid || !isprime || !out || rows <= 0 || cols <= 0 || limit < 0) {
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        isprime[i] = 1;
    }
    if (limit >= 0) isprime[0] = 0;
    if (limit >= 1) isprime[1] = 0;

    for (int p = 2; (long long)p * p <= limit; ++p) {
        if (isprime[p]) {
            for (int k = p * p; k <= limit; k += p) {
                isprime[k] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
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
                    int v = grid[row_base + cc];
                    int x = (v >= 0) ? v : -v;
                    if (x <= limit && isprime[x]) {
                        acc += v;
                    }
                }
            }
            out[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_weighted_neighborhood_sum(const int *grid, int rows, int cols, int limit, unsigned char *isprime, int *out)
{
    if (!grid || !isprime || !out || rows <= 0 || cols <= 0 || limit < 0) {
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        isprime[i] = 1;
    }
    if (limit >= 0) {
        isprime[0] = 0;
    }
    if (limit >= 1) {
        isprime[1] = 0;
    }

    for (int p = 2; (long long)p * p <= limit; ++p) {
        if (isprime[p]) {
            for (int k = p * p; k <= limit; k += p) {
                isprime[k] = 0;
            }
        }
    }

    if ((const void *)grid == (const void *)out) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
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
                        int v = grid[row_base + cc];
                        unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                        if (x <= (unsigned int)limit && isprime[x]) {
                            acc += v;
                        }
                    }
                }
                out[r * cols + c] = acc;
            }
        }
        return;
    }

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *prev = buf0;
    int *curr = buf1;
    int *next = buf2;

    for (int c = 0; c < cols; ++c) {
        prev[c] = 0;
    }

    {
        const int *row = grid;
        for (int c = 0; c < cols; ++c) {
            int v = row[c];
            unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            curr[c] = (x <= (unsigned int)limit && isprime[x]) ? v : 0;
        }
    }

    if (rows > 1) {
        const int *row = grid + cols;
        for (int c = 0; c < cols; ++c) {
            int v = row[c];
            unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
            next[c] = (x <= (unsigned int)limit && isprime[x]) ? v : 0;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + r * cols;

        if (cols > 0) {
            int acc = prev[0] + curr[0] + next[0];
            if (cols > 1) {
                acc += prev[1] + curr[1] + next[1];
            }
            out_row[0] = acc;
        }

        if (cols > 1) {
            int last = cols - 1;
            int acc = prev[last] + curr[last] + next[last];
            acc += prev[last - 1] + curr[last - 1] + next[last - 1];
            out_row[last] = acc;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v_up_l = __riscv_vle32_v_i32m1((const int32_t *)(prev + c - 1), vl);
            vint32m1_t v_up_c = __riscv_vle32_v_i32m1((const int32_t *)(prev + c), vl);
            vint32m1_t v_up_r = __riscv_vle32_v_i32m1((const int32_t *)(prev + c + 1), vl);

            vint32m1_t v_md_l = __riscv_vle32_v_i32m1((const int32_t *)(curr + c - 1), vl);
            vint32m1_t v_md_c = __riscv_vle32_v_i32m1((const int32_t *)(curr + c), vl);
            vint32m1_t v_md_r = __riscv_vle32_v_i32m1((const int32_t *)(curr + c + 1), vl);

            vint32m1_t v_dn_l = __riscv_vle32_v_i32m1((const int32_t *)(next + c - 1), vl);
            vint32m1_t v_dn_c = __riscv_vle32_v_i32m1((const int32_t *)(next + c), vl);
            vint32m1_t v_dn_r = __riscv_vle32_v_i32m1((const int32_t *)(next + c + 1), vl);

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_up_l, v_up_c, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up_r, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_md_l, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_md_c, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_md_r, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_l, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_c, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_r, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), v_sum, vl);
            c += (int)vl;
        }

        int *tmp = prev;
        prev = curr;
        curr = next;
        next = tmp;

        int rr = r + 2;
        if (rr < rows) {
            const int *row = grid + rr * cols;
            for (int cc = 0; cc < cols; ++cc) {
                int v = row[cc];
                unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
                next[cc] = (x <= (unsigned int)limit && isprime[x]) ? v : 0;
            }
        } else {
            for (int cc = 0; cc < cols; ++cc) {
                next[cc] = 0;
            }
        }
    }
}
