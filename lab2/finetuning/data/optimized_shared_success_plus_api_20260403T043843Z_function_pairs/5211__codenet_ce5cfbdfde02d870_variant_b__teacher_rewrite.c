/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5211
 * Dataset record id: teacher::codenet_ce5cfbdfde02d870_variant_b::grounded_direct_v1
 * sample_id: codenet_ce5cfbdfde02d870_variant_b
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
void sieve_style_neighborhood_score(int rows, int cols, int stride, unsigned char *mask, int *score) {
    if (rows <= 0 || cols <= 0 || stride < cols || mask == 0 || score == 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        for (int c = 0; c < cols; ++c) {
            mask[base + c] = (c < 2) ? 1u : 0u;
            score[base + c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        int row_shift = r & 1;
        for (int p = 2; p < cols; ++p) {
            if (mask[base + p] == 0u) {
                int start = p + p + row_shift;
                for (int m = start; m < cols; m += p) {
                    mask[base + m] = 1u;
                }
            }
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nbase = (r + dr) * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += (mask[nbase + c + dc] == 0u) ? 1 : 0;
                }
            }
            score[r * stride + c] = sum;
        }
    }

    for (int r = 0; r < rows; ++r) {
        score[r * stride] = 0;
        if (cols > 1) {
            score[r * stride + cols - 1] = 0;
        }
    }

    for (int c = 0; c < cols; ++c) {
        score[c] = 0;
        if (rows > 1) {
            score[(rows - 1) * stride + c] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_style_neighborhood_score(int rows, int cols, int stride, unsigned char *mask, int *score)
{
    if (rows <= 0 || cols <= 0 || stride < cols || mask == 0 || score == 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        for (int c = 0; c < cols; ++c) {
            mask[base + c] = (c < 2) ? 1u : 0u;
            score[base + c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        int row_shift = r & 1;
        for (int p = 2; p < cols; ++p) {
            if (mask[base + p] == 0u) {
                int start = p + p + row_shift;
                for (int m = start; m < cols; m += p) {
                    mask[base + m] = 1u;
                }
            }
        }
    }

    if (rows > 2 && cols > 2) {
        int interior = cols - 2;
        for (int r = 1; r < rows - 1; ++r) {
            unsigned char *row0 = mask + (r - 1) * stride;
            unsigned char *row1 = mask + r * stride;
            unsigned char *row2 = mask + (r + 1) * stride;
            int *out = score + r * stride + 1;

            int i = 0;
            while (i < interior) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(interior - i));

                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                vuint8m1_t vsum = vzero;

                vuint8m1_t a0 = __riscv_vle8_v_u8m1(row0 + i, vl);
                vuint8m1_t a1 = __riscv_vle8_v_u8m1(row0 + i + 1, vl);
                vuint8m1_t a2 = __riscv_vle8_v_u8m1(row0 + i + 2, vl);
                vuint8m1_t b0 = __riscv_vle8_v_u8m1(row1 + i, vl);
                vuint8m1_t b1 = __riscv_vle8_v_u8m1(row1 + i + 1, vl);
                vuint8m1_t b2 = __riscv_vle8_v_u8m1(row1 + i + 2, vl);
                vuint8m1_t c0 = __riscv_vle8_v_u8m1(row2 + i, vl);
                vuint8m1_t c1 = __riscv_vle8_v_u8m1(row2 + i + 1, vl);
                vuint8m1_t c2 = __riscv_vle8_v_u8m1(row2 + i + 2, vl);

                vbool8_t m;
                vuint8m1_t vone;

                m = __riscv_vmseq_vx_u8m1_b8(a0, 0, vl);
                vone = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m, vl);
                vsum = __riscv_vadd_vv_u8m1(vsum, vone, vl);

                m = __riscv_vmseq_vx_u8m1_b8(a1, 0, vl);
                vone = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m, vl);
                vsum = __riscv_vadd_vv_u8m1(vsum, vone, vl);

                m = __riscv_vmseq_vx_u8m1_b8(a2, 0, vl);
                vone = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m, vl);
                vsum = __riscv_vadd_vv_u8m1(vsum, vone, vl);

                m = __riscv_vmseq_vx_u8m1_b8(b0, 0, vl);
                vone = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m, vl);
                vsum = __riscv_vadd_vv_u8m1(vsum, vone, vl);

                m = __riscv_vmseq_vx_u8m1_b8(b1, 0, vl);
                vone = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m, vl);
                vsum = __riscv_vadd_vv_u8m1(vsum, vone, vl);

                m = __riscv_vmseq_vx_u8m1_b8(b2, 0, vl);
                vone = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m, vl);
                vsum = __riscv_vadd_vv_u8m1(vsum, vone, vl);

                m = __riscv_vmseq_vx_u8m1_b8(c0, 0, vl);
                vone = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m, vl);
                vsum = __riscv_vadd_vv_u8m1(vsum, vone, vl);

                m = __riscv_vmseq_vx_u8m1_b8(c1, 0, vl);
                vone = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m, vl);
                vsum = __riscv_vadd_vv_u8m1(vsum, vone, vl);

                m = __riscv_vmseq_vx_u8m1_b8(c2, 0, vl);
                vone = __riscv_vmerge_vxm_u8m1(vzero, (uint8_t)1, m, vl);
                vsum = __riscv_vadd_vv_u8m1(vsum, vone, vl);

                vuint32m4_t vsum32 = __riscv_vzext_vf4_u32m4(vsum, vl);
                __riscv_vse32_v_u32m4((uint32_t *)(out + i), vsum32, vl);

                i += (int)vl;
            }
        }
    }
}
