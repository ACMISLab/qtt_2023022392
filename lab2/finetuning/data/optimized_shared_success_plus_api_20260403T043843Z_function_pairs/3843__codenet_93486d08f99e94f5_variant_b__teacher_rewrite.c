/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3843
 * Dataset record id: teacher::codenet_93486d08f99e94f5_variant_b::grounded_direct_v1
 * sample_id: codenet_93486d08f99e94f5_variant_b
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
void prime_block_neighbor_filter(const int *src, int *dst, int rows, int cols, int max_value, unsigned char *is_prime) {
    if (!src || !dst || !is_prime || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p * p <= max_value; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j <= max_value; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4 < rows ? br + 4 : rows;
        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4 < cols ? bc + 4 : cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int acc = 0;

                    for (int nr = r - 1; nr <= r + 1; ++nr) {
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        int base = nr * cols;

                        for (int nc = c - 1; nc <= c + 1; ++nc) {
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }

                            int v = src[base + nc];
                            int av = v < 0 ? (max_value + 1) : v;
                            int w = (av <= max_value && is_prime[av]) ? 3 : 1;
                            acc += v * w;
                        }
                    }

                    dst[r * cols + c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_block_neighbor_filter(const int *src, int *dst, int rows, int cols, int max_value, unsigned char *is_prime)
{
    if (!src || !dst || !is_prime || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }
    for (int p = 2; p * p <= max_value; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j <= max_value; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int nr = r - 1; nr <= r + 1; ++nr) {
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    int base = nr * cols;
                    for (int nc = c - 1; nc <= c + 1; ++nc) {
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }
                        int v = src[base + nc];
                        int av = (v < 0) ? (max_value + 1) : v;
                        int w = (av <= max_value && is_prime[av]) ? 3 : 1;
                        acc += v * w;
                    }
                }
                dst[r * cols + c] = acc;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int acc_top = 0;
        for (int nr = 0; nr <= 1; ++nr) {
            int base = nr * cols;
            for (int nc = c - 1; nc <= c + 1; ++nc) {
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                int v = src[base + nc];
                int av = (v < 0) ? (max_value + 1) : v;
                int w = (av <= max_value && is_prime[av]) ? 3 : 1;
                acc_top += v * w;
            }
        }
        dst[c] = acc_top;
    }

    for (int c = 0; c < cols; ++c) {
        int acc_bot = 0;
        for (int nr = rows - 2; nr <= rows - 1; ++nr) {
            int base = nr * cols;
            for (int nc = c - 1; nc <= c + 1; ++nc) {
                if (nc < 0 || nc >= cols) {
                    continue;
                }
                int v = src[base + nc];
                int av = (v < 0) ? (max_value + 1) : v;
                int w = (av <= max_value && is_prime[av]) ? 3 : 1;
                acc_bot += v * w;
            }
        }
        dst[(rows - 1) * cols + c] = acc_bot;
    }

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *w_prev = buf0;
    int *w_curr = buf1;
    int *w_next = buf2;

    for (int c = 0; c < cols; ++c) {
        int v0 = src[c];
        int av0 = (v0 < 0) ? (max_value + 1) : v0;
        int w0 = (av0 <= max_value && is_prime[av0]) ? 3 : 1;
        w_prev[c] = v0 * w0;

        int v1 = src[cols + c];
        int av1 = (v1 < 0) ? (max_value + 1) : v1;
        int w1 = (av1 <= max_value && is_prime[av1]) ? 3 : 1;
        w_curr[c] = v1 * w1;

        int v2 = src[2 * cols + c];
        int av2 = (v2 < 0) ? (max_value + 1) : v2;
        int w2 = (av2 <= max_value && is_prime[av2]) ? 3 : 1;
        w_next[c] = v2 * w2;
    }

    for (int r = 1; r <= rows - 2; ++r) {
        int out_base = r * cols;

        dst[out_base] =
            w_prev[0] + w_prev[1] +
            w_curr[0] + w_curr[1] +
            w_next[0] + w_next[1];

        int c = 1;
        while (c < cols - 1) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - 1 - c));

            vint32m1_t p_l = __riscv_vle32_v_i32m1(w_prev + c - 1, vl);
            vint32m1_t p_m = __riscv_vle32_v_i32m1(w_prev + c, vl);
            vint32m1_t p_r = __riscv_vle32_v_i32m1(w_prev + c + 1, vl);

            vint32m1_t m_l = __riscv_vle32_v_i32m1(w_curr + c - 1, vl);
            vint32m1_t m_m = __riscv_vle32_v_i32m1(w_curr + c, vl);
            vint32m1_t m_r = __riscv_vle32_v_i32m1(w_curr + c + 1, vl);

            vint32m1_t n_l = __riscv_vle32_v_i32m1(w_next + c - 1, vl);
            vint32m1_t n_m = __riscv_vle32_v_i32m1(w_next + c, vl);
            vint32m1_t n_r = __riscv_vle32_v_i32m1(w_next + c + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(p_l, p_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, p_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n_r, vl);

            __riscv_vse32_v_i32m1(dst + out_base + c, sum, vl);
            c += (int)vl;
        }

        dst[out_base + cols - 1] =
            w_prev[cols - 2] + w_prev[cols - 1] +
            w_curr[cols - 2] + w_curr[cols - 1] +
            w_next[cols - 2] + w_next[cols - 1];

        if (r < rows - 2) {
            int *tmp = w_prev;
            w_prev = w_curr;
            w_curr = w_next;
            w_next = tmp;

            int next_row = r + 2;
            int base = next_row * cols;
            for (int cc = 0; cc < cols; ++cc) {
                int v = src[base + cc];
                int av = (v < 0) ? (max_value + 1) : v;
                int w = (av <= max_value && is_prime[av]) ? 3 : 1;
                w_next[cc] = v * w;
            }
        }
    }
}
