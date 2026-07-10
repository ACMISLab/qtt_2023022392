/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5139
 * Dataset record id: teacher::codenet_cad58ed652eee319_variant_b::grounded_direct_v1
 * sample_id: codenet_cad58ed652eee319_variant_b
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
void compute_prime_neighborhood_scores(const int *input, int rows, int cols, int max_value, int *is_prime, int *scores)
{
    if (!input || !is_prime || !scores || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    if (max_value >= 0) {
        is_prime[0] = 0;
    }
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= max_value / p; ++p) {
        if (is_prime[p]) {
            for (int k = p * p; k <= max_value; k += p) {
                is_prime[k] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r_begin = (r > 0) ? (r - 1) : r;
        int r_end = (r + 1 < rows) ? (r + 1) : r;

        for (int c = 0; c < cols; ++c) {
            int c_begin = (c > 0) ? (c - 1) : c;
            int c_end = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                const int *row_ptr = input + rr * cols;
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    int v = row_ptr[cc];
                    if (v >= 0 && v <= max_value && is_prime[v]) {
                        sum += v;
                    }
                }
            }

            scores[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_prime_neighborhood_scores(const int *input, int rows, int cols, int max_value, int *is_prime, int *scores)
{
    if (!input || !is_prime || !scores || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    int i = 0;
    while (i <= max_value) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(max_value - i) + 1);
        vint32m2_t ones = __riscv_vmv_v_x_i32m2(1, vl);
        __riscv_vse32_v_i32m2(is_prime + i, ones, vl);
        i += (int)vl;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= max_value / p; ++p) {
        if (is_prime[p]) {
            for (int k = p * p; k <= max_value; k += p) {
                is_prime[k] = 0;
            }
        }
    }

    {
        int filtered[cols];
        for (int r = 0; r < rows; ++r) {
            const int *row_ptr = input + r * cols;
            int *hrow = scores + r * cols;

            for (int c = 0; c < cols; ++c) {
                int v = row_ptr[c];
                filtered[c] = (v >= 0 && v <= max_value && is_prime[v]) ? v : 0;
            }

            if (cols == 1) {
                hrow[0] = filtered[0];
            } else {
                hrow[0] = filtered[0] + filtered[1];

                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m2((size_t)((cols - 1) - c));
                    vint32m2_t left = __riscv_vle32_v_i32m2(filtered + c - 1, vl);
                    vint32m2_t mid = __riscv_vle32_v_i32m2(filtered + c, vl);
                    vint32m2_t right = __riscv_vle32_v_i32m2(filtered + c + 1, vl);
                    vint32m2_t sum = __riscv_vadd_vv_i32m2(left, mid, vl);
                    sum = __riscv_vadd_vv_i32m2(sum, right, vl);
                    __riscv_vse32_v_i32m2(hrow + c, sum, vl);
                    c += (int)vl;
                }

                hrow[cols - 1] = filtered[cols - 2] + filtered[cols - 1];
            }
        }
    }

    if (rows == 1) {
        return;
    }

    {
        int prev_buf[cols];
        int cur_buf[cols];
        int *prev_h = prev_buf;
        int *cur_h = cur_buf;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(cols - c));
            vint32m2_t v = __riscv_vle32_v_i32m2(scores + c, vl);
            __riscv_vse32_v_i32m2(prev_h + c, v, vl);
            c += (int)vl;
        }

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(cols - c));
            vint32m2_t a = __riscv_vle32_v_i32m2(prev_h + c, vl);
            vint32m2_t b = __riscv_vle32_v_i32m2(scores + cols + c, vl);
            vint32m2_t s = __riscv_vadd_vv_i32m2(a, b, vl);
            __riscv_vse32_v_i32m2(scores + c, s, vl);
            c += (int)vl;
        }

        for (int r = 1; r < rows - 1; ++r) {
            int *row_h = scores + r * cols;
            const int *next_h = scores + (r + 1) * cols;

            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m2((size_t)(cols - c));
                vint32m2_t v = __riscv_vle32_v_i32m2(row_h + c, vl);
                __riscv_vse32_v_i32m2(cur_h + c, v, vl);
                c += (int)vl;
            }

            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m2((size_t)(cols - c));
                vint32m2_t a = __riscv_vle32_v_i32m2(prev_h + c, vl);
                vint32m2_t b = __riscv_vle32_v_i32m2(cur_h + c, vl);
                vint32m2_t d = __riscv_vle32_v_i32m2(next_h + c, vl);
                vint32m2_t s = __riscv_vadd_vv_i32m2(a, b, vl);
                s = __riscv_vadd_vv_i32m2(s, d, vl);
                __riscv_vse32_v_i32m2(row_h + c, s, vl);
                c += (int)vl;
            }

            int *tmp = prev_h;
            prev_h = cur_h;
            cur_h = tmp;
        }

        int *last_h = scores + (rows - 1) * cols;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(cols - c));
            vint32m2_t a = __riscv_vle32_v_i32m2(prev_h + c, vl);
            vint32m2_t b = __riscv_vle32_v_i32m2(last_h + c, vl);
            vint32m2_t s = __riscv_vadd_vv_i32m2(a, b, vl);
            __riscv_vse32_v_i32m2(last_h + c, s, vl);
            c += (int)vl;
        }
    }
}
