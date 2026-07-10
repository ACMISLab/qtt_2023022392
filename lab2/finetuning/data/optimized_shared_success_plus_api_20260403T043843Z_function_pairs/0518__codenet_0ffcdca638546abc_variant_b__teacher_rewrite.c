/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0518
 * Dataset record id: teacher::codenet_0ffcdca638546abc_variant_b::grounded_direct_v1
 * sample_id: codenet_0ffcdca638546abc_variant_b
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
void prime_index_neighborhood_accumulate(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int row_prime[rows];
    int col_prime[cols];

    for (int r = 0; r < rows; ++r) {
        row_prime[r] = (r >= 2) ? 1 : 0;
    }
    for (int c = 0; c < cols; ++c) {
        col_prime[c] = (c >= 2) ? 1 : 0;
    }

    for (int i = 2; i * i < rows; ++i) {
        if (row_prime[i]) {
            for (int j = i + i; j < rows; j += i) {
                row_prime[j] = 0;
            }
        }
    }

    for (int i = 2; i * i < cols; ++i) {
        if (col_prime[i]) {
            for (int j = i + i; j < cols; j += i) {
                col_prime[j] = 0;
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
            int count = 0;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                int base = rr * cols;
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    if (row_prime[rr] && col_prime[cc]) {
                        sum += src[base + cc];
                        ++count;
                    }
                }
            }

            if (count > 0) {
                dst[r * cols + c] = sum / count;
            } else {
                dst[r * cols + c] = src[r * cols + c];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_index_neighborhood_accumulate(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int row_prime[rows];
    int col_prime[cols];
    int col_window[cols];
    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *prev_buf = buf0;
    int *curr_buf = buf1;
    int *next_buf = buf2;

    for (int r = 0; r < rows; ++r) {
        row_prime[r] = (r >= 2) ? 1 : 0;
    }
    for (int c = 0; c < cols; ++c) {
        col_prime[c] = (c >= 2) ? 1 : 0;
    }

    for (int i = 2; i * i < rows; ++i) {
        if (row_prime[i]) {
            for (int j = i + i; j < rows; j += i) {
                row_prime[j] = 0;
            }
        }
    }

    for (int i = 2; i * i < cols; ++i) {
        if (col_prime[i]) {
            for (int j = i + i; j < cols; j += i) {
                col_prime[j] = 0;
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        int c_begin = (c > 0) ? (c - 1) : c;
        int c_end = (c + 1 < cols) ? (c + 1) : c;
        int w = 0;
        for (int cc = c_begin; cc <= c_end; ++cc) {
            w += col_prime[cc];
        }
        col_window[c] = w;
    }

    for (int c = 0; c < cols; ++c) {
        prev_buf[c] = 0;
    }

    if (row_prime[0]) {
        const int *s0 = src;
        for (int c = 0; c < cols; ++c) {
            curr_buf[c] = col_prime[c] ? s0[c] : 0;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            curr_buf[c] = 0;
        }
    }

    if (rows > 1 && row_prime[1]) {
        const int *s1 = src + cols;
        for (int c = 0; c < cols; ++c) {
            next_buf[c] = col_prime[c] ? s1[c] : 0;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next_buf[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_factor = row_prime[r];
        int row_base = r * cols;

        if (r > 0) {
            row_factor += row_prime[r - 1];
        }
        if (r + 1 < rows) {
            row_factor += row_prime[r + 1];
        }

        if (cols == 1) {
            int sum0 = curr_buf[0];
            if (r > 0) {
                sum0 += prev_buf[0];
            }
            if (r + 1 < rows) {
                sum0 += next_buf[0];
            }

            int cnt0 = row_factor * col_window[0];
            if (cnt0 > 0) {
                dst[row_base] = sum0 / cnt0;
            } else {
                dst[row_base] = src[row_base];
            }
        } else {
            int sum_left = curr_buf[0] + curr_buf[1];
            if (r > 0) {
                sum_left += prev_buf[0] + prev_buf[1];
            }
            if (r + 1 < rows) {
                sum_left += next_buf[0] + next_buf[1];
            }

            int cnt_left = row_factor * col_window[0];
            if (cnt_left > 0) {
                dst[row_base] = sum_left / cnt_left;
            } else {
                dst[row_base] = src[row_base];
            }

            int sum_right = curr_buf[cols - 2] + curr_buf[cols - 1];
            if (r > 0) {
                sum_right += prev_buf[cols - 2] + prev_buf[cols - 1];
            }
            if (r + 1 < rows) {
                sum_right += next_buf[cols - 2] + next_buf[cols - 1];
            }

            int cnt_right = row_factor * col_window[cols - 1];
            if (cnt_right > 0) {
                dst[row_base + cols - 1] = sum_right / cnt_right;
            } else {
                dst[row_base + cols - 1] = src[row_base + cols - 1];
            }

            if (cols > 2) {
                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                    vint32m1_t sum_v = __riscv_vmv_v_x_i32m1(0, vl);

                    if (r > 0) {
                        vint32m1_t p0 = __riscv_vle32_v_i32m1(prev_buf + c - 1, vl);
                        vint32m1_t p1 = __riscv_vle32_v_i32m1(prev_buf + c, vl);
                        vint32m1_t p2 = __riscv_vle32_v_i32m1(prev_buf + c + 1, vl);
                        vint32m1_t ps = __riscv_vadd_vv_i32m1(p0, p1, vl);
                        ps = __riscv_vadd_vv_i32m1(ps, p2, vl);
                        sum_v = __riscv_vadd_vv_i32m1(sum_v, ps, vl);
                    }

                    {
                        vint32m1_t c0 = __riscv_vle32_v_i32m1(curr_buf + c - 1, vl);
                        vint32m1_t c1 = __riscv_vle32_v_i32m1(curr_buf + c, vl);
                        vint32m1_t c2 = __riscv_vle32_v_i32m1(curr_buf + c + 1, vl);
                        vint32m1_t cs = __riscv_vadd_vv_i32m1(c0, c1, vl);
                        cs = __riscv_vadd_vv_i32m1(cs, c2, vl);
                        sum_v = __riscv_vadd_vv_i32m1(sum_v, cs, vl);
                    }

                    if (r + 1 < rows) {
                        vint32m1_t n0 = __riscv_vle32_v_i32m1(next_buf + c - 1, vl);
                        vint32m1_t n1 = __riscv_vle32_v_i32m1(next_buf + c, vl);
                        vint32m1_t n2 = __riscv_vle32_v_i32m1(next_buf + c + 1, vl);
                        vint32m1_t ns = __riscv_vadd_vv_i32m1(n0, n1, vl);
                        ns = __riscv_vadd_vv_i32m1(ns, n2, vl);
                        sum_v = __riscv_vadd_vv_i32m1(sum_v, ns, vl);
                    }

                    vint32m1_t v_colw = __riscv_vle32_v_i32m1(col_window + c, vl);
                    vint32m1_t v_cnt = __riscv_vmul_vx_i32m1(v_colw, row_factor, vl);
                    vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(v_cnt, 0, vl);
                    vint32m1_t v_safe_cnt = __riscv_vmerge_vxm_i32m1(v_cnt, 1, m_zero, vl);
                    vint32m1_t v_q = __riscv_vdiv_vv_i32m1(sum_v, v_safe_cnt, vl);

                    vint32m1_t v_src = __riscv_vle32_v_i32m1(src + row_base + c, vl);
                    vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_q, v_src, m_zero, vl);
                    __riscv_vse32_v_i32m1(dst + row_base + c, v_out, vl);

                    c += (int)vl;
                }
            }
        }

        if (r + 1 < rows) {
            int *tmp = prev_buf;
            prev_buf = curr_buf;
            curr_buf = next_buf;
            next_buf = tmp;

            int new_row = r + 2;
            if (new_row < rows && row_prime[new_row]) {
                const int *s = src + new_row * cols;
                for (int c = 0; c < cols; ++c) {
                    next_buf[c] = col_prime[c] ? s[c] : 0;
                }
            } else {
                for (int c = 0; c < cols; ++c) {
                    next_buf[c] = 0;
                }
            }
        }
    }
}
