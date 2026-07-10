/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2791
 * Dataset record id: teacher::codenet_66d1396d3fc0c179_variant_b::grounded_direct_v1
 * sample_id: codenet_66d1396d3fc0c179_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
unsigned long long hash_lowercase_blocks(const char *grid, int rows, int cols, int stride, const unsigned int bases[5])
{
    unsigned long long h1 = 0ULL;
    unsigned long long h2 = 0ULL;
    unsigned long long m1 = bases[3] ? (unsigned long long)bases[3] : 1000003ULL;
    unsigned long long m2 = bases[4] ? (unsigned long long)bases[4] : 1000033ULL;
    unsigned long long mix = bases[2] ? (unsigned long long)bases[2] : 10007ULL;
    unsigned int b0 = bases[0] ? bases[0] : 911382323U;
    unsigned int b1 = bases[1] ? bases[1] : 972663749U;

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            unsigned int block_sum = 0U;
            int r_end = (br + 2 < rows) ? (br + 2) : rows;
            int c_end = (bc + 2 < cols) ? (bc + 2) : cols;

            for (int r = br; r < r_end; ++r) {
                const char *row_ptr = grid + r * stride;
                for (int c = bc; c < c_end; ++c) {
                    unsigned char ch = (unsigned char)row_ptr[c];
                    if (ch >= 'A' && ch <= 'Z') {
                        ch = (unsigned char)(ch - 'A' + 'a');
                    }
                    if (ch >= 'a' && ch <= 'z') {
                        block_sum += (unsigned int)(ch - 'a' + 1U);
                    } else {
                        block_sum += (unsigned int)(ch & 31U);
                    }
                }
            }

            h1 = (h1 * (unsigned long long)b0 + block_sum) % m1;
            h2 = (h2 * (unsigned long long)b1 + ((block_sum + (unsigned int)(br + bc)) % mix)) % m2;
        }
    }

    return h1 * (mix + 13893829ULL) + h2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long hash_lowercase_blocks(const char *grid, int rows, int cols, int stride,
                                         const unsigned int bases[5])
{
    unsigned long long h1 = 0ULL;
    unsigned long long h2 = 0ULL;
    unsigned long long m1 = bases[3] ? (unsigned long long)bases[3] : 1000003ULL;
    unsigned long long m2 = bases[4] ? (unsigned long long)bases[4] : 1000033ULL;
    unsigned long long mix = bases[2] ? (unsigned long long)bases[2] : 10007ULL;
    unsigned int b0 = bases[0] ? bases[0] : 911382323U;
    unsigned int b1 = bases[1] ? bases[1] : 972663749U;

    if (rows <= 0 || cols <= 0) {
        return h1 * (mix + 13893829ULL) + h2;
    }

    uint8_t row0_scores[cols];
    uint8_t row1_scores[cols];

    for (int br = 0; br < rows; br += 2) {
        const uint8_t *row0 = (const uint8_t *)(grid + (long long)br * (long long)stride);
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c));
            vuint8m1_t v = __riscv_vle8_v_u8m1(row0 + c, vl);
            v = __riscv_vor_vx_u8m1(v, 0x20, vl);

            vuint8m1_t vdiff = __riscv_vsub_vx_u8m1(v, (uint8_t)'a', vl);
            vbool8_t is_letter = __riscv_vmsleu_vx_u8m1_b8(vdiff, 25, vl);
            vuint8m1_t letter_score = __riscv_vadd_vx_u8m1(vdiff, 1, vl);
            vuint8m1_t other_score = __riscv_vand_vx_u8m1(v, 31, vl);
            vuint8m1_t score = __riscv_vmerge_vvm_u8m1(letter_score, other_score, is_letter, vl);
            __riscv_vse8_v_u8m1(row0_scores + c, score, vl);
            c += (int)vl;
        }

        int has_row1 = (br + 1 < rows);
        if (has_row1) {
            const uint8_t *row1 = (const uint8_t *)(grid + (long long)(br + 1) * (long long)stride);
            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c));
                vuint8m1_t v = __riscv_vle8_v_u8m1(row1 + c, vl);
                v = __riscv_vor_vx_u8m1(v, 0x20, vl);

                vuint8m1_t vdiff = __riscv_vsub_vx_u8m1(v, (uint8_t)'a', vl);
                vbool8_t is_letter = __riscv_vmsleu_vx_u8m1_b8(vdiff, 25, vl);
                vuint8m1_t letter_score = __riscv_vadd_vx_u8m1(vdiff, 1, vl);
                vuint8m1_t other_score = __riscv_vand_vx_u8m1(v, 31, vl);
                vuint8m1_t score = __riscv_vmerge_vvm_u8m1(letter_score, other_score, is_letter, vl);
                __riscv_vse8_v_u8m1(row1_scores + c, score, vl);
                c += (int)vl;
            }
        }

        for (int bc = 0; bc < cols; bc += 2) {
            unsigned int block_sum = (unsigned int)row0_scores[bc];
            if (bc + 1 < cols) {
                block_sum += (unsigned int)row0_scores[bc + 1];
            }
            if (has_row1) {
                block_sum += (unsigned int)row1_scores[bc];
                if (bc + 1 < cols) {
                    block_sum += (unsigned int)row1_scores[bc + 1];
                }
            }

            h1 = (h1 * (unsigned long long)b0 + (unsigned long long)block_sum) % m1;
            h2 = (h2 * (unsigned long long)b1 +
                  ((unsigned long long)(block_sum + (unsigned int)(br + bc)) % mix)) %
                 m2;
        }
    }

    return h1 * (mix + 13893829ULL) + h2;
}
