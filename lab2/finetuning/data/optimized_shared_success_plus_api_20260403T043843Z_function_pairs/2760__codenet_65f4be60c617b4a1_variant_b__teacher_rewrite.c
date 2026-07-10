/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2760
 * Dataset record id: teacher::codenet_65f4be60c617b4a1_variant_b::grounded_direct_v1
 * sample_id: codenet_65f4be60c617b4a1_variant_b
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
void build_prime_neighborhood_scores(const int *grid, int rows, int cols, int max_value, unsigned char *prime_flags, int *scores) {
    if (!grid || !prime_flags || !scores || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        prime_flags[i] = 1;
    }
    prime_flags[0] = 0;
    if (max_value >= 1) {
        prime_flags[1] = 0;
    }

    for (int p = 2; p <= max_value / p; ++p) {
        if (prime_flags[p]) {
            for (int multiple = p * p; multiple <= max_value; multiple += p) {
                prime_flags[multiple] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_offset = r * cols;
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int nrow_offset = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    long long v = (long long)grid[nrow_offset + cc];
                    if (v < 0) {
                        v = -v;
                    }
                    if (v <= max_value && prime_flags[(int)v]) {
                        acc += (int)v;
                    }
                }
            }
            scores[row_offset + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_neighborhood_scores(const int *grid, int rows, int cols, int max_value, unsigned char *prime_flags, int *scores)
{
    if (!grid || !prime_flags || !scores || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    extern void *malloc(size_t);
    extern void free(void *);

    for (int i = 0; i <= max_value; ++i) {
        prime_flags[i] = 1;
    }
    prime_flags[0] = 0;
    if (max_value >= 1) {
        prime_flags[1] = 0;
    }
    for (int p = 2; p <= max_value / p; ++p) {
        if (prime_flags[p]) {
            for (int multiple = p * p; multiple <= max_value; multiple += p) {
                prime_flags[multiple] = 0;
            }
        }
    }

    size_t total = (size_t)rows * (size_t)cols;
    int *contrib = (int *)malloc(total * sizeof(int));
    if (!contrib) {
        for (int r = 0; r < rows; ++r) {
            int row_offset = r * cols;
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int nrow_offset = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        long long v = (long long)grid[nrow_offset + cc];
                        if (v < 0) {
                            v = -v;
                        }
                        if (v <= max_value && prime_flags[(int)v]) {
                            acc += (int)v;
                        }
                    }
                }
                scores[row_offset + c] = acc;
            }
        }
        return;
    }

    for (size_t i = 0; i < total; ++i) {
        long long v = (long long)grid[i];
        if (v < 0) {
            v = -v;
        }
        if (v <= max_value && prime_flags[(int)v]) {
            contrib[i] = (int)v;
        } else {
            contrib[i] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        acc += contrib[base + cc];
                    }
                }
                scores[r * cols + c] = acc;
            }
        } else {
            int acc_left = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                int base = rr * cols;
                for (int dc = 0; dc <= 1; ++dc) {
                    int cc = dc;
                    if (cc < cols) {
                        acc_left += contrib[base + cc];
                    }
                }
            }
            scores[r * cols] = acc_left;

            if (cols > 1) {
                int acc_right = 0;
                int c = cols - 1;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    int base = rr * cols;
                    for (int dc = -1; dc <= 0; ++dc) {
                        int cc = c + dc;
                        if (cc >= 0) {
                            acc_right += contrib[base + cc];
                        }
                    }
                }
                scores[r * cols + c] = acc_right;
            }
        }
    }

    if (rows > 2 && cols > 2) {
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            int interior_end = cols - 1;
            int top_base = (r - 1) * cols;
            int mid_base = r * cols;
            int bot_base = (r + 1) * cols;

            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                const int *top_ptr = contrib + top_base + (c - 1);
                const int *mid_ptr = contrib + mid_base + (c - 1);
                const int *bot_ptr = contrib + bot_base + (c - 1);

                vint32m1_t t0 = __riscv_vle32_v_i32m1(top_ptr, vl);
                vint32m1_t t1 = __riscv_vle32_v_i32m1(top_ptr + 1, vl);
                vint32m1_t t2 = __riscv_vle32_v_i32m1(top_ptr + 2, vl);

                vint32m1_t m0 = __riscv_vle32_v_i32m1(mid_ptr, vl);
                vint32m1_t m1 = __riscv_vle32_v_i32m1(mid_ptr + 1, vl);
                vint32m1_t m2 = __riscv_vle32_v_i32m1(mid_ptr + 2, vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1(bot_ptr, vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(bot_ptr + 1, vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(bot_ptr + 2, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

                __riscv_vse32_v_i32m1(scores + mid_base + c, sum, vl);
                c += (int)vl;
            }
        }
    }

    free(contrib);
}
