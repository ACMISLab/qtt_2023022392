/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3461
 * Dataset record id: teacher::codenet_8361bd07ca12c6ad_variant_b::grounded_direct_v1
 * sample_id: codenet_8361bd07ca12c6ad_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void refine_masked_matrix_tail(const unsigned char *b, const float *src, float *dst, int rows, int cols)
{
    if (!b || !src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            dst[row_base + c] = src[row_base + c];
        }

        int pos;
        int tail_start = 0;
        int found_gap = 0;

        for (pos = cols - 1; pos >= 0; --pos) {
            if (!b[row_base + pos]) {
                tail_start = pos + 1;
                found_gap = 1;
                break;
            }
        }
        if (!found_gap) {
            tail_start = 0;
        }

        float tail_sum = 0.0f;
        int tail_count = 0;
        for (int c = tail_start; c < cols; ++c) {
            if (b[row_base + c]) {
                tail_sum += src[row_base + c];
                ++tail_count;
            }
        }
        float tail_mean = tail_count > 0 ? tail_sum / (float)tail_count : 0.0f;

        for (pos--; pos >= 0; --pos) {
            if (b[row_base + pos]) {
                float nbr_sum = 0.0f;
                int nbr_count = 0;
                int r0 = r > 0 ? r - 1 : r;
                int r1 = r + 1 < rows ? r + 1 : r;
                int c0 = pos > 0 ? pos - 1 : pos;
                int c1 = pos + 1 < cols ? pos + 1 : pos;

                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        nbr_sum += src[base + cc];
                        ++nbr_count;
                    }
                }

                dst[row_base + pos] = 0.5f * (nbr_sum / (float)nbr_count) + 0.5f * tail_mean;
            }
        }

        for (int c = tail_start; c < cols; ++c) {
            if (b[row_base + c]) {
                float block_sum = 0.0f;
                int block_count = 0;
                int r0 = r > 0 ? r - 1 : r;
                int r1 = r + 1 < rows ? r + 1 : r;
                int c0 = c > 0 ? c - 1 : c;
                int c1 = c + 1 < cols ? c + 1 : c;

                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        block_sum += src[base + cc];
                        ++block_count;
                    }
                }

                dst[row_base + c] = 0.7f * (block_sum / (float)block_count) + 0.3f * tail_mean;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void refine_masked_matrix_tail(const unsigned char *b, const float *src, float *dst, int rows,
                               int cols)
{
    if (!b || !src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + row_base + c, vl);
            __riscv_vse32_v_f32m1(dst + row_base + c, v, vl);
            c += (int)vl;
        }

        int pos;
        int tail_start = 0;
        int found_gap = 0;

        for (pos = cols - 1; pos >= 0; --pos) {
            if (!b[row_base + pos]) {
                tail_start = pos + 1;
                found_gap = 1;
                break;
            }
        }
        if (!found_gap) {
            tail_start = 0;
        }

        int tail_count = cols - tail_start;
        float tail_mean = 0.0f;
        if (tail_count > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            int off = tail_start;
            int remaining = tail_count;
            while (remaining >= (int)vlmax) {
                vfloat32m1_t v = __riscv_vle32_v_f32m1(src + row_base + off, vlmax);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
                off += (int)vlmax;
                remaining -= (int)vlmax;
            }
            if (remaining > 0) {
                float tmp[vlmax];
                for (int t = 0; t < remaining; ++t) tmp[t] = src[row_base + off + t];
                for (int t = remaining; t < (int)vlmax; ++t) tmp[t] = 0.0f;
                vfloat32m1_t v = __riscv_vle32_v_f32m1((const float *)tmp, vlmax);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
            }

            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            float tail_sum = __riscv_vfmv_f_s_f32m1_f32(red);
            tail_mean = tail_sum / (float)tail_count;
        }

        for (pos--; pos >= 0; --pos) {
            if (b[row_base + pos]) {
                float nbr_sum = 0.0f;
                int nbr_count = 0;
                int r0 = r > 0 ? r - 1 : r;
                int r1 = r + 1 < rows ? r + 1 : r;
                int c0 = pos > 0 ? pos - 1 : pos;
                int c1 = pos + 1 < cols ? pos + 1 : pos;

                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        nbr_sum += src[base + cc];
                        ++nbr_count;
                    }
                }

                dst[row_base + pos] = 0.5f * (nbr_sum / (float)nbr_count) + 0.5f * tail_mean;
            }
        }

        for (int c = tail_start; c < cols; ++c) {
            if (b[row_base + c]) {
                float block_sum = 0.0f;
                int block_count = 0;
                int r0 = r > 0 ? r - 1 : r;
                int r1 = r + 1 < rows ? r + 1 : r;
                int c0 = c > 0 ? c - 1 : c;
                int c1 = c + 1 < cols ? c + 1 : c;

                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        block_sum += src[base + cc];
                        ++block_count;
                    }
                }

                dst[row_base + c] =
                    0.7f * (block_sum / (float)block_count) + 0.3f * tail_mean;
            }
        }
    }
}
