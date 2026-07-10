/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3887
 * Dataset record id: teacher::codenet_949b176dfde604c4_variant_b::grounded_direct_v1
 * sample_id: codenet_949b176dfde604c4_variant_b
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
int compute_increasing_column_neighborhood_score(const int *src, int rows, int cols, int limit, int *out) {
    if (src == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            out[r * cols + c] = -1;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = src[c];
        if (v <= limit) {
            out[c] = v;
        }
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int best = -1;
            int cur = src[r * cols + c];
            for (int p = 0; p < c; ++p) {
                int prev = out[(r - 1) * cols + p];
                if (prev < 0) {
                    continue;
                }
                int cand = prev + cur;
                if (cand <= limit && cand > best) {
                    best = cand;
                }
            }
            out[r * cols + c] = best;
        }
    }

    int best_last_row = -1;
    for (int c = 0; c < cols; ++c) {
        int v = out[(rows - 1) * cols + c];
        if (v > best_last_row) {
            best_last_row = v;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (out[idx] < 0) {
                continue;
            }

            int neighborhood = src[idx];
            if (r > 0) {
                neighborhood += src[(r - 1) * cols + c];
            }
            if (r + 1 < rows) {
                neighborhood += src[(r + 1) * cols + c];
            }
            if (c > 0) {
                neighborhood += src[r * cols + (c - 1)];
            }
            if (c + 1 < cols) {
                neighborhood += src[r * cols + (c + 1)];
            }

            out[idx] += neighborhood;
        }
    }

    return best_last_row;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_increasing_column_neighborhood_score(const int *src, int rows, int cols, int limit, int *out)
{
    if (src == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + i), vneg1, vl);
            i += (int)vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int v = src[c];
        if (v <= limit) {
            out[c] = v;
        }
    }

    for (int r = 1; r < rows; ++r) {
        const int *prev_row = out + (r - 1) * cols;
        const int *src_row = src + r * cols;
        int *out_row = out + r * cols;

        if (cols > 0) {
            out_row[0] = -1;
        }

        for (int c = 1; c < cols; ++c) {
            int cur = src_row[c];
            int p = 0;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
            int32_t best_buf[vlmax];
            vint32m1_t vbest_init = __riscv_vmv_v_x_i32m1(-1, vlmax);
            __riscv_vse32_v_i32m1(best_buf, vbest_init, vlmax);

            while (p < c) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c - p));
                vint32m1_t vbest = __riscv_vle32_v_i32m1((const int32_t *)best_buf, vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev_row + p), vl);

                vbool32_t m_prev_neg = __riscv_vmslt_vx_i32m1_b32(vprev, 0, vl);
                vbool32_t m_prev_nonneg = __riscv_vmnot_m_b32(m_prev_neg, vl);

                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, cur, vl);
                vint32m1_t vlimit = __riscv_vmv_v_x_i32m1(limit, vl);
                vbool32_t m_limit_lt_cand = __riscv_vmslt_vv_i32m1_b32(vlimit, vcand, vl);
                vbool32_t m_cand_le_limit = __riscv_vmnot_m_b32(m_limit_lt_cand, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_prev_nonneg, m_cand_le_limit, vl);

                vbest = __riscv_vmax_vv_i32m1_m(m_valid, vbest, vcand, vl);
                __riscv_vse32_v_i32m1(best_buf, vbest, vl);

                p += (int)vl;
            }

            vint32m1_t vbest_full = __riscv_vle32_v_i32m1((const int32_t *)best_buf, vlmax);
            vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest_full, vbest_init, vlmax);
            out_row[c] = __riscv_vmv_x_s_i32m1_i32(vred);
        }
    }

    int best_last_row = -1;
    {
        int base = (rows - 1) * cols;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
        int32_t best_buf[vlmax];
        vint32m1_t vbest_init = __riscv_vmv_v_x_i32m1(-1, vlmax);
        __riscv_vse32_v_i32m1(best_buf, vbest_init, vlmax);

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vbest = __riscv_vle32_v_i32m1((const int32_t *)best_buf, vl);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(out + base + c), vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, v, vl);
            __riscv_vse32_v_i32m1(best_buf, vbest, vl);
            c += (int)vl;
        }

        vint32m1_t vbest_full = __riscv_vle32_v_i32m1((const int32_t *)best_buf, vlmax);
        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest_full, vbest_init, vlmax);
        best_last_row = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;

        if (cols == 1) {
            if (out[row_off] >= 0) {
                int neighborhood = src[row_off];
                if (r > 0) {
                    neighborhood += src[(r - 1) * cols];
                }
                if (r + 1 < rows) {
                    neighborhood += src[(r + 1) * cols];
                }
                out[row_off] += neighborhood;
            }
            continue;
        }

        {
            int c = 1;
            int interior = cols - 2;
            int done = 0;

            while (done < interior) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior - done));
                int col = c + done;
                const int *center_ptr = src + row_off + col;
                const int *left_ptr = center_ptr - 1;
                const int *right_ptr = center_ptr + 1;

                vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)center_ptr, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)left_ptr, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)right_ptr, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                if (r > 0) {
                    const int *up_ptr = src + (r - 1) * cols + col;
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)up_ptr, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                }
                if (r + 1 < rows) {
                    const int *down_ptr = src + (r + 1) * cols + col;
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)down_ptr, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                }

                int32_t *out_ptr = (int32_t *)(out + row_off + col);
                vint32m1_t vout = __riscv_vle32_v_i32m1((const int32_t *)out_ptr, vl);
                vbool32_t m_out_neg = __riscv_vmslt_vx_i32m1_b32(vout, 0, vl);
                vbool32_t m_out_nonneg = __riscv_vmnot_m_b32(m_out_neg, vl);
                vint32m1_t vout_new = __riscv_vadd_vv_i32m1(vout, vsum, vl);
                vout = __riscv_vmerge_vvm_i32m1(vout, vout_new, m_out_nonneg, vl);
                __riscv_vse32_v_i32m1(out_ptr, vout, vl);

                done += (int)vl;
            }
        }

        {
            int c = 0;
            if (out[row_off + c] >= 0) {
                int neighborhood = src[row_off + c];
                if (r > 0) {
                    neighborhood += src[(r - 1) * cols + c];
                }
                if (r + 1 < rows) {
                    neighborhood += src[(r + 1) * cols + c];
                }
                neighborhood += src[row_off + (c + 1)];
                out[row_off + c] += neighborhood;
            }
        }

        {
            int c = cols - 1;
            if (out[row_off + c] >= 0) {
                int neighborhood = src[row_off + c];
                if (r > 0) {
                    neighborhood += src[(r - 1) * cols + c];
                }
                if (r + 1 < rows) {
                    neighborhood += src[(r + 1) * cols + c];
                }
                neighborhood += src[row_off + (c - 1)];
                out[row_off + c] += neighborhood;
            }
        }
    }

    return best_last_row;
}
