/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4168
 * Dataset record id: teacher::codenet_a01a69e3a5f2ccac_variant_b::grounded_direct_v1
 * sample_id: codenet_a01a69e3a5f2ccac_variant_b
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
void sieve_masked_neighborhood_average(const float *src, float *dst, int rows, int cols, unsigned char *row_mask, unsigned char *col_mask) {
    if (!src || !dst || !row_mask || !col_mask || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        row_mask[r] = 1;
    }
    for (int c = 0; c < cols; ++c) {
        col_mask[c] = 1;
    }

    for (int f = 2; f * f < rows; ++f) {
        if (row_mask[f]) {
            for (int r = f * 2; r < rows; r += f) {
                row_mask[r] = 0;
            }
        }
    }
    for (int f = 2; f * f < cols; ++f) {
        if (col_mask[f]) {
            for (int c = f * 2; c < cols; c += f) {
                col_mask[c] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            if (!row_mask[r] || !col_mask[c]) {
                dst[r_base + c] = 0.0f;
                continue;
            }

            float sum = 0.0f;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    if (row_mask[rr] && col_mask[cc]) {
                        sum += src[rr_base + cc];
                        ++count;
                    }
                }
            }

            dst[r_base + c] = (count > 0) ? (sum / (float)count) : 0.0f;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_masked_neighborhood_average(const float *src, float *dst, int rows, int cols, unsigned char *row_mask, unsigned char *col_mask)
{
    if (!src || !dst || !row_mask || !col_mask || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        row_mask[r] = 1;
    }
    for (int c = 0; c < cols; ++c) {
        col_mask[c] = 1;
    }

    for (int f = 2; f * f < rows; ++f) {
        if (row_mask[f]) {
            for (int r = f * 2; r < rows; r += f) {
                row_mask[r] = 0;
            }
        }
    }
    for (int f = 2; f * f < cols; ++f) {
        if (col_mask[f]) {
            for (int c = f * 2; c < cols; c += f) {
                col_mask[c] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r_base = r * cols;
        if (!row_mask[r]) {
            int c0 = 0;
            while (c0 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                __riscv_vse32_v_f32m1(dst + r_base + c0, vzero, vl);
                c0 += (int)vl;
            }
            continue;
        }

        int rr_list[3];
        int row_count = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr >= 0 && rr < rows && row_mask[rr]) {
                rr_list[row_count++] = rr;
            }
        }

        if (cols < 3) {
            for (int c = 0; c < cols; ++c) {
                if (!col_mask[c]) {
                    dst[r_base + c] = 0.0f;
                    continue;
                }
                float sum = 0.0f;
                int count = 0;
                for (int i = 0; i < row_count; ++i) {
                    int rr = rr_list[i];
                    int rr_base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        if (col_mask[cc]) {
                            sum += src[rr_base + cc];
                            ++count;
                        }
                    }
                }
                dst[r_base + c] = (count > 0) ? (sum / (float)count) : 0.0f;
            }
            continue;
        }

        for (int edge = 0; edge < 2; ++edge) {
            int c = (edge == 0) ? 0 : (cols - 1);
            if (!col_mask[c]) {
                dst[r_base + c] = 0.0f;
                continue;
            }
            float sum = 0.0f;
            int count = 0;
            for (int i = 0; i < row_count; ++i) {
                int rr = rr_list[i];
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    if (col_mask[cc]) {
                        sum += src[rr_base + cc];
                        ++count;
                    }
                }
            }
            dst[r_base + c] = (count > 0) ? (sum / (float)count) : 0.0f;
        }

        float denom1 = (float)row_count;
        float denom2 = denom1 * 2.0f;
        float denom3 = denom1 * 3.0f;

        int c = 1;
        int end = cols - 1;
        while (c < end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));

            vuint8mf4_t m_left = __riscv_vle8_v_u8mf4((const uint8_t *)(col_mask + c - 1), vl);
            vuint8mf4_t m_mid = __riscv_vle8_v_u8mf4((const uint8_t *)(col_mask + c), vl);
            vuint8mf4_t m_right = __riscv_vle8_v_u8mf4((const uint8_t *)(col_mask + c + 1), vl);

            vbool32_t left_on = __riscv_vmsne_vx_u8mf4_b32(m_left, 0, vl);
            vbool32_t mid_on = __riscv_vmsne_vx_u8mf4_b32(m_mid, 0, vl);
            vbool32_t right_on = __riscv_vmsne_vx_u8mf4_b32(m_right, 0, vl);

            vuint8mf4_t cnt = __riscv_vadd_vv_u8mf4(__riscv_vadd_vv_u8mf4(m_left, m_mid, vl), m_right, vl);
            vbool32_t cnt2 = __riscv_vmseq_vx_u8mf4_b32(cnt, 2, vl);
            vbool32_t cnt3 = __riscv_vmseq_vx_u8mf4_b32(cnt, 3, vl);

            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t vsum = vzero;
            for (int i = 0; i < row_count; ++i) {
                int rr = rr_list[i];
                const float *rowp = src + (rr * cols + c);

                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(rowp - 1, vl);
                vfloat32m1_t vmid = __riscv_vle32_v_f32m1(rowp, vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(rowp + 1, vl);

                vleft = __riscv_vmerge_vvm_f32m1(vzero, vleft, left_on, vl);
                vmid = __riscv_vmerge_vvm_f32m1(vzero, vmid, mid_on, vl);
                vright = __riscv_vmerge_vvm_f32m1(vzero, vright, right_on, vl);

                vfloat32m1_t vrow = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(vleft, vmid, vl), vright, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vrow, vl);
            }

            vfloat32m1_t vden = __riscv_vfmv_v_f_f32m1(denom1, vl);
            vden = __riscv_vfmerge_vfm_f32m1(vden, denom2, cnt2, vl);
            vden = __riscv_vfmerge_vfm_f32m1(vden, denom3, cnt3, vl);

            vfloat32m1_t vavg = __riscv_vfdiv_vv_f32m1(vsum, vden, vl);
            vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vzero, vavg, mid_on, vl);
            __riscv_vse32_v_f32m1(dst + r_base + c, vout, vl);

            c += (int)vl;
        }
    }
}
