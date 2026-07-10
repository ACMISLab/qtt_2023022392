/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2708
 * Dataset record id: teacher::codenet_63fe198a35c70dd9_variant_b::grounded_direct_v1
 * sample_id: codenet_63fe198a35c70dd9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int splice_tail_block_2d(float *grid, int rows, int cols, int stride, const float *tail, int tail_len)
{
    int r = 0;
    int modified = 0;

    if (!grid || !tail || rows <= 0 || cols <= 0 || stride < cols || tail_len <= 0 || tail_len > cols) {
        return 0;
    }

    while (r < rows) {
        float *row = grid + r * stride;
        float *p = row;

        while (p < row + cols && *p != 0.0f) {
            p++;
        }

        if (p + tail_len <= row + cols) {
            int k = 0;
            while (k < tail_len) {
                int c = (int)(p - row) + k;
                float left = (c > 0) ? row[c - 1] : 0.0f;
                float up = (r > 0) ? grid[(r - 1) * stride + c] : 0.0f;
                float diag = (r > 0 && c > 0) ? grid[(r - 1) * stride + c - 1] : 0.0f;
                p[k] = tail[k] + 0.5f * left + 0.3f * up + 0.2f * diag;
                k++;
            }
        } else {
            int keep = cols - tail_len;
            int c = 0;
            while (c < keep) {
                row[c] = row[c + tail_len];
                c++;
            }
            c = 0;
            while (c < tail_len) {
                int col = keep + c;
                float up = (r > 0) ? grid[(r - 1) * stride + col] : 0.0f;
                float left = (col > 0) ? row[col - 1] : 0.0f;
                row[col] = tail[c] + 0.6f * left + 0.4f * up;
                c++;
            }
        }

        modified++;
        r++;
    }

    return modified;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int splice_tail_block_2d(float *grid, int rows, int cols, int stride, const float *tail, int tail_len)
{
    int r = 0;
    int modified = 0;

    if (!grid || !tail || rows <= 0 || cols <= 0 || stride < cols || tail_len <= 0 || tail_len > cols) {
        return 0;
    }

    while (r < rows) {
        float *row = grid + r * stride;
        float *p = row;
        float *row_end = row + cols;
        size_t remaining = (size_t)cols;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vfloat32m1_t vrow = __riscv_vle32_v_f32m1(p, vl);
            vbool32_t mz = __riscv_vmfeq_vf_f32m1_b32(vrow, 0.0f, vl);
            long first = __riscv_vfirst_m_b32(mz, vl);
            if (first >= 0) {
                p += (size_t)first;
                break;
            }
            p += vl;
            remaining -= vl;
        }

        if (p > row_end) {
            p = row_end;
        }

        if (p + tail_len <= row + cols) {
            int start = (int)(p - row);
            int k = 0;

            if (r > 0) {
                const float *up_row = grid + (r - 1) * stride;

                if (start == 0) {
                    p[0] = tail[0] + 0.3f * up_row[0];
                    k = 1;
                }

                while (k < tail_len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(tail_len - k));
                    vfloat32m1_t vtail = __riscv_vle32_v_f32m1(tail + k, vl);
                    vfloat32m1_t vup = __riscv_vle32_v_f32m1(up_row + start + k, vl);
                    vfloat32m1_t vdiag = __riscv_vle32_v_f32m1(up_row + start + k - 1, vl);
                    vfloat32m1_t vbase = __riscv_vfmul_vf_f32m1(vup, 0.3f, vl);
                    vfloat32m1_t vdiag_scaled = __riscv_vfmul_vf_f32m1(vdiag, 0.2f, vl);
                    vbase = __riscv_vfadd_vv_f32m1(vbase, vdiag_scaled, vl);
                    vbase = __riscv_vfadd_vv_f32m1(vbase, vtail, vl);
                    __riscv_vse32_v_f32m1(p + k, vbase, vl);
                    k += (int)vl;
                }
            } else {
                while (k < tail_len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(tail_len - k));
                    vfloat32m1_t vtail = __riscv_vle32_v_f32m1(tail + k, vl);
                    __riscv_vse32_v_f32m1(p + k, vtail, vl);
                    k += (int)vl;
                }
            }

            k = 0;
            while (k < tail_len) {
                int c = start + k;
                float left = (c > 0) ? row[c - 1] : 0.0f;
                p[k] = p[k] + 0.5f * left;
                k++;
            }
        } else {
            int keep = cols - tail_len;
            int c = 0;

            while (c < keep) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(keep - c));
                vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(row + c + tail_len, vl);
                __riscv_vse32_v_f32m1(row + c, vsrc, vl);
                c += (int)vl;
            }

            c = 0;
            if (r > 0) {
                const float *up_row = grid + (r - 1) * stride + keep;
                while (c < tail_len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(tail_len - c));
                    vfloat32m1_t vtail = __riscv_vle32_v_f32m1(tail + c, vl);
                    vfloat32m1_t vup = __riscv_vle32_v_f32m1(up_row + c, vl);
                    vfloat32m1_t vbase = __riscv_vfmul_vf_f32m1(vup, 0.4f, vl);
                    vbase = __riscv_vfadd_vv_f32m1(vbase, vtail, vl);
                    __riscv_vse32_v_f32m1(row + keep + c, vbase, vl);
                    c += (int)vl;
                }
            } else {
                while (c < tail_len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(tail_len - c));
                    vfloat32m1_t vtail = __riscv_vle32_v_f32m1(tail + c, vl);
                    __riscv_vse32_v_f32m1(row + keep + c, vtail, vl);
                    c += (int)vl;
                }
            }

            c = 0;
            while (c < tail_len) {
                int col = keep + c;
                float left = (col > 0) ? row[col - 1] : 0.0f;
                row[col] = row[col] + 0.6f * left;
                c++;
            }
        }

        modified++;
        r++;
    }

    return modified;
}
