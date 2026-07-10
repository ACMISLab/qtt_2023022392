/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5170
 * Dataset record id: teacher::codenet_cc93ba410defa503_variant_b::grounded_direct_v1
 * sample_id: codenet_cc93ba410defa503_variant_b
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
void build_prime_neighborhood_map(int rows, int cols, int limit, int *spf, int *primes, int *matrix, int *score) {
    int r, c, i, j;
    int total = rows * cols;
    int prime_count = 0;
    const int tile = 8;

    if (rows <= 0 || cols <= 0 || limit <= 2) {
        for (i = 0; i < total; ++i) {
            matrix[i] = 0;
            score[i] = 0;
        }
        if (limit > 0) spf[0] = 0;
        if (limit > 1) spf[1] = 1;
        return;
    }

    for (i = 0; i < limit; ++i) {
        spf[i] = 0;
    }
    spf[1] = 1;

    for (i = 2; i < limit; ++i) {
        if (spf[i] == 0) {
            spf[i] = i;
            primes[prime_count++] = i;
        }
        for (j = 0; j < prime_count; ++j) {
            int p = primes[j];
            long long composite = (long long)i * (long long)p;
            if (composite >= limit || p > spf[i]) {
                break;
            }
            spf[(int)composite] = p;
        }
    }

    for (r = 0; r < rows; r += tile) {
        int r_end = r + tile;
        if (r_end > rows) r_end = rows;

        for (c = 0; c < cols; c += tile) {
            int c_end = c + tile;
            if (c_end > cols) c_end = cols;

            for (i = r; i < r_end; ++i) {
                int *row_ptr = matrix + i * cols;
                for (j = c; j < c_end; ++j) {
                    int linear = i * cols + j;
                    int key = 2 + (linear % (limit - 2));
                    int val = spf[key];
                    row_ptr[j] = val + ((i ^ j) & 1);
                }
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int rr0 = (r > 0) ? (r - 1) : r;
            int rr1 = (r + 1 < rows) ? (r + 1) : r;
            int cc0 = (c > 0) ? (c - 1) : c;
            int cc1 = (c + 1 < cols) ? (c + 1) : c;
            int acc = 0;

            for (i = rr0; i <= rr1; ++i) {
                int *row_ptr = matrix + i * cols;
                for (j = cc0; j <= cc1; ++j) {
                    int v = row_ptr[j];
                    if (v < limit) {
                        acc += spf[v];
                    } else {
                        acc += spf[2 + (v % (limit - 2))];
                    }
                }
            }

            score[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_neighborhood_map(int rows, int cols, int limit, int *spf, int *primes, int *matrix, int *score)
{
    int r, c, i, j;
    int total = rows * cols;
    int prime_count = 0;
    const int tile = 8;

    if (rows <= 0 || cols <= 0 || limit <= 2) {
        for (i = 0; i < total; ++i) {
            matrix[i] = 0;
            score[i] = 0;
        }
        if (limit > 0) spf[0] = 0;
        if (limit > 1) spf[1] = 1;
        return;
    }

    for (i = 0; i < limit; ++i) {
        spf[i] = 0;
    }
    spf[1] = 1;

    for (i = 2; i < limit; ++i) {
        if (spf[i] == 0) {
            spf[i] = i;
            primes[prime_count++] = i;
        }
        for (j = 0; j < prime_count; ++j) {
            int p = primes[j];
            long long composite = (long long)i * (long long)p;
            if (composite >= limit || p > spf[i]) {
                break;
            }
            spf[(int)composite] = p;
        }
    }

    const int mod_base = limit - 2;

    {
        for (r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (c = 0; c < cols; ++c) {
                int linear = row_base + c;
                int key = 2 + (linear % mod_base);
                int v = spf[key] + ((r ^ c) & 1);
                if (v < limit) {
                    score[linear] = spf[v];
                } else {
                    score[linear] = spf[2 + (v % mod_base)];
                }
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                int rr0 = (r > 0) ? (r - 1) : r;
                int rr1 = (r + 1 < rows) ? (r + 1) : r;
                int cc0 = (c > 0) ? (c - 1) : c;
                int cc1 = (c + 1 < cols) ? (c + 1) : c;
                int acc = 0;
                for (i = rr0; i <= rr1; ++i) {
                    int *row_ptr = score + i * cols;
                    for (j = cc0; j <= cc1; ++j) {
                        acc += row_ptr[j];
                    }
                }
                matrix[r * cols + c] = acc;
            }
        }
    } else {
        {
            int *out_row = matrix;
            int *row0 = score;
            int *row1 = score + cols;
            for (c = 0; c < cols; ++c) {
                int cc0 = (c > 0) ? (c - 1) : c;
                int cc1 = (c + 1 < cols) ? (c + 1) : c;
                int acc = 0;
                for (j = cc0; j <= cc1; ++j) {
                    acc += row0[j];
                    acc += row1[j];
                }
                out_row[c] = acc;
            }
        }

        for (r = 1; r < rows - 1; ++r) {
            int *top = score + (r - 1) * cols;
            int *mid = score + r * cols;
            int *bot = score + (r + 1) * cols;
            int *out = matrix + r * cols;

            out[0] = top[0] + top[1] + mid[0] + mid[1] + bot[0] + bot[1];

            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t t0 = __riscv_vle32_v_i32m1(top + c - 1, vl);
                vint32m1_t t1 = __riscv_vle32_v_i32m1(top + c, vl);
                vint32m1_t t2 = __riscv_vle32_v_i32m1(top + c + 1, vl);

                vint32m1_t m0 = __riscv_vle32_v_i32m1(mid + c - 1, vl);
                vint32m1_t m1 = __riscv_vle32_v_i32m1(mid + c, vl);
                vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + c + 1, vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1(bot + c - 1, vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(bot + c, vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + c + 1, vl);

                vint32m1_t s_top = __riscv_vadd_vv_i32m1(t0, t1, vl);
                s_top = __riscv_vadd_vv_i32m1(s_top, t2, vl);

                vint32m1_t s_mid = __riscv_vadd_vv_i32m1(m0, m1, vl);
                s_mid = __riscv_vadd_vv_i32m1(s_mid, m2, vl);

                vint32m1_t s_bot = __riscv_vadd_vv_i32m1(b0, b1, vl);
                s_bot = __riscv_vadd_vv_i32m1(s_bot, b2, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(s_top, s_mid, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s_bot, vl);

                __riscv_vse32_v_i32m1(out + c, sum, vl);
                c += (int)vl;
            }

            out[cols - 1] = top[cols - 2] + top[cols - 1] +
                            mid[cols - 2] + mid[cols - 1] +
                            bot[cols - 2] + bot[cols - 1];
        }

        {
            int *out_row = matrix + (rows - 1) * cols;
            int *row0 = score + (rows - 2) * cols;
            int *row1 = score + (rows - 1) * cols;
            for (c = 0; c < cols; ++c) {
                int cc0 = (c > 0) ? (c - 1) : c;
                int cc1 = (c + 1 < cols) ? (c + 1) : c;
                int acc = 0;
                for (j = cc0; j <= cc1; ++j) {
                    acc += row0[j];
                    acc += row1[j];
                }
                out_row[c] = acc;
            }
        }
    }

    for (r = 0; r < rows; ++r) {
        int *src = matrix + r * cols;
        int *dst = score + r * cols;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + c, vl);
            __riscv_vse32_v_i32m1(dst + c, v, vl);
            c += (int)vl;
        }
    }

    {
        for (r = 0; r < rows; r += tile) {
            int r_end = r + tile;
            if (r_end > rows) r_end = rows;

            for (c = 0; c < cols; c += tile) {
                int c_end = c + tile;
                if (c_end > cols) c_end = cols;

                for (i = r; i < r_end; ++i) {
                    int *row_ptr = matrix + i * cols;
                    for (j = c; j < c_end; ++j) {
                        int linear = i * cols + j;
                        int key = 2 + (linear % mod_base);
                        int val = spf[key];
                        row_ptr[j] = val + ((i ^ j) & 1);
                    }
                }
            }
        }
    }
}
