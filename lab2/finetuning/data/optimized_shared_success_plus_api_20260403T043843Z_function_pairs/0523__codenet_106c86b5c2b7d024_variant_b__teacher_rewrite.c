/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0523
 * Dataset record id: teacher::codenet_106c86b5c2b7d024_variant_b::grounded_direct_v1
 * sample_id: codenet_106c86b5c2b7d024_variant_b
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
int score_alpha_runs_2d(const char *grid, int rows, int cols, int *scores, int score_cap) {
    if (grid == 0 || scores == 0 || rows <= 0 || cols <= 0 || score_cap <= 0) {
        return 0;
    }

    int produced = 0;
    int longest = 0;

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            char ch = grid[r * cols + c];
            int alpha = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');

            if (!alpha) {
                ++c;
                continue;
            }

            int run_len = 0;
            while (c + run_len < cols) {
                char cur = grid[r * cols + c + run_len];
                int cur_alpha = (cur >= 'a' && cur <= 'z') || (cur >= 'A' && cur <= 'Z');
                if (!cur_alpha) {
                    break;
                }
                ++run_len;
            }

            if (run_len > longest) {
                longest = run_len;
            }

            int neighborhood_sum = 0;
            for (int x = c; x < c + run_len; ++x) {
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = x + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        char nb = grid[rr * cols + cc];
                        int nb_alpha = (nb >= 'a' && nb <= 'z') || (nb >= 'A' && nb <= 'Z');
                        neighborhood_sum += nb_alpha ? 1 : -1;
                    }
                }
            }

            if (produced < score_cap) {
                scores[produced] = neighborhood_sum;
            }
            ++produced;
            c += run_len;
        }
    }

    scores[(produced < score_cap) ? produced : (score_cap - 1)] = longest;
    return produced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_alpha_runs_2d(const char *grid, int rows, int cols, int *scores, int score_cap)
{
    if (grid == 0 || scores == 0 || rows <= 0 || cols <= 0 || score_cap <= 0) {
        return 0;
    }

    int produced = 0;
    int longest = 0;

    int row_buf0[cols];
    int row_buf1[cols];
    int row_buf2[cols];
    int *row_prev = row_buf0;
    int *row_cur = row_buf1;
    int *row_next = row_buf2;
    int has_prev = 0;
    int has_next = (rows > 1) ? 1 : 0;

    {
        const char *src = grid;
        for (int c = 0; c < cols; ++c) {
            char ch = src[c];
            int alpha = ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'));
            row_cur[c] = alpha ? 1 : -1;
        }
    }

    if (has_next) {
        const char *src = grid + cols;
        for (int c = 0; c < cols; ++c) {
            char ch = src[c];
            int alpha = ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'));
            row_next[c] = alpha ? 1 : -1;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            if (row_cur[c] < 0) {
                ++c;
                continue;
            }

            int run_len = 0;
            int remaining_run = cols - c;
            while (remaining_run > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_run);
                vint32m1_t v = __riscv_vle32_v_i32m1(row_cur + c + run_len, vl);
                vbool32_t mask = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
                long trues = __riscv_vcpop_m_b32(mask, vl);
                if (trues == (long)vl) {
                    run_len += (int)vl;
                    remaining_run -= (int)vl;
                } else {
                    vbool32_t inv = __riscv_vmnot_m_b32(mask, vl);
                    long first_false = __riscv_vfirst_m_b32(inv, vl);
                    if (first_false < 0) {
                        first_false = (long)vl;
                    }
                    run_len += (int)first_false;
                    break;
                }
            }

            if (run_len > longest) {
                longest = run_len;
            }

            int neighborhood_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_sign = 0;
                if (dr < 0) {
                    if (!has_prev) {
                        continue;
                    }
                    row_sign = row_prev;
                } else if (dr == 0) {
                    row_sign = row_cur;
                } else {
                    if (!has_next) {
                        continue;
                    }
                    row_sign = row_next;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int start = c + dc;
                    int end = c + run_len + dc;

                    if (start < 0) {
                        start = 0;
                    }
                    if (end > cols) {
                        end = cols;
                    }

                    int len = end - start;
                    if (len <= 0) {
                        continue;
                    }

                    const int *p = row_sign + start;
                    size_t remaining = (size_t)len;
                    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, 1);

                    while (remaining > 0) {
                        size_t vl = __riscv_vsetvl_e32m1(remaining);
                        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                        acc = __riscv_vredsum_vs_i32m1_i32m1(v, acc, vl);
                        p += vl;
                        remaining -= vl;
                    }

                    int partial = 0;
                    __riscv_vse32_v_i32m1(&partial, acc, 1);
                    neighborhood_sum += partial;
                }
            }

            if (produced < score_cap) {
                scores[produced] = neighborhood_sum;
            }
            ++produced;
            c += run_len;
        }

        if (r + 1 < rows) {
            int *tmp = row_prev;
            row_prev = row_cur;
            row_cur = row_next;
            row_next = tmp;
            has_prev = 1;

            int next_row = r + 2;
            has_next = (next_row < rows) ? 1 : 0;
            if (has_next) {
                const char *src = grid + next_row * cols;
                for (int cc = 0; cc < cols; ++cc) {
                    char ch = src[cc];
                    int alpha = ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'));
                    row_next[cc] = alpha ? 1 : -1;
                }
            }
        }
    }

    scores[(produced < score_cap) ? produced : (score_cap - 1)] = longest;
    return produced;
}
