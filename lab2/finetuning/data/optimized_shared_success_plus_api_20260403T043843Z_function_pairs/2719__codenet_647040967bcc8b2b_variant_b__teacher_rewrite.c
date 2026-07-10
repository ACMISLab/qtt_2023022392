/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2719
 * Dataset record id: teacher::codenet_647040967bcc8b2b_variant_b::grounded_direct_v1
 * sample_id: codenet_647040967bcc8b2b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void accumulate_neighbors_into_blocks(const int *matrix, int rows, int cols, int stride, unsigned long long blocks[][8], int block_rows)
{
    int br, w, r, c;

    for (br = 0; br < block_rows; ++br) {
        for (w = 0; w < 8; ++w) {
            blocks[br][w] = 0ULL;
        }
    }

    if (rows < 3 || cols < 3 || block_rows <= 0) {
        return;
    }

    for (r = 1; r < rows - 1; ++r) {
        const int *up = matrix + (r - 1) * stride;
        const int *mid = matrix + r * stride;
        const int *down = matrix + (r + 1) * stride;
        br = r % block_rows;

        for (c = 1; c < cols - 1; ++c) {
            int sum9 = up[c - 1] + up[c] + up[c + 1]
                     + mid[c - 1] + mid[c] + mid[c + 1]
                     + down[c - 1] + down[c] + down[c + 1];
            unsigned long long mix = (unsigned long long)(unsigned int)r * 17ULL
                                   + (unsigned long long)(unsigned int)c * 13ULL;
            unsigned long long v = (unsigned long long)(((unsigned int)sum9 ^ (unsigned int)mix) & 0xFFu);
            int word = ((c - 1) >> 3) & 7;
            int shift = ((c - 1) & 7) * 8;

            blocks[br][word] |= (v << shift);
        }
    }

    for (br = 0; br < block_rows; ++br) {
        for (w = 1; w < 8; ++w) {
            int s = (br + w) & 7;
            blocks[br][w] ^= (blocks[br][w - 1] >> s);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_neighbors_into_blocks(const int *matrix, int rows, int cols, int stride, unsigned long long blocks[][8], int block_rows)
{
    int br, w, r, c;

    for (br = 0; br < block_rows; ++br) {
        for (w = 0; w < 8; ++w) {
            blocks[br][w] = 0ULL;
        }
    }

    if (rows < 3 || cols < 3 || block_rows <= 0) {
        return;
    }

    for (r = 1; r < rows - 1; ++r) {
        const int *up = matrix + (r - 1) * stride;
        const int *mid = matrix + r * stride;
        const int *down = matrix + (r + 1) * stride;
        const uint8_t *upb = (const uint8_t *)up;
        const uint8_t *midb = (const uint8_t *)mid;
        const uint8_t *downb = (const uint8_t *)down;

        br = r % block_rows;
        const uint8_t r_term = (uint8_t)((unsigned)r * 17u);

        c = 1;
        while (c < cols - 1) {
            int count = (cols - 1) - c;
            if (count > 8) count = 8;
            size_t vl = __riscv_vsetvl_e8m1((size_t)count);

            if ((int)vl != count) {
                for (int cc = c; cc < c + count; ++cc) {
                    int sum9 = up[cc - 1] + up[cc] + up[cc + 1] + mid[cc - 1] + mid[cc] + mid[cc + 1] +
                               down[cc - 1] + down[cc] + down[cc + 1];
                    unsigned long long mix = (unsigned long long)(unsigned int)r * 17ULL + (unsigned long long)(unsigned int)cc * 13ULL;
                    unsigned long long v = (unsigned long long)(((unsigned int)sum9 ^ (unsigned int)mix) & 0xFFu);
                    int word = ((cc - 1) >> 3) & 7;
                    int shift = ((cc - 1) & 7) * 8;
                    blocks[br][word] |= (v << shift);
                }
                c += count;
                continue;
            }

            const size_t byte_stride = 4;
            const uint8_t *p_up_l = upb + byte_stride * (size_t)(c - 1);
            const uint8_t *p_up_m = upb + byte_stride * (size_t)(c + 0);
            const uint8_t *p_up_r = upb + byte_stride * (size_t)(c + 1);
            const uint8_t *p_mid_l = midb + byte_stride * (size_t)(c - 1);
            const uint8_t *p_mid_m = midb + byte_stride * (size_t)(c + 0);
            const uint8_t *p_mid_r = midb + byte_stride * (size_t)(c + 1);
            const uint8_t *p_down_l = downb + byte_stride * (size_t)(c - 1);
            const uint8_t *p_down_m = downb + byte_stride * (size_t)(c + 0);
            const uint8_t *p_down_r = downb + byte_stride * (size_t)(c + 1);

            vuint8m1_t sum = __riscv_vlse8_v_u8m1(p_up_l, (ptrdiff_t)byte_stride, vl);
            sum = __riscv_vadd_vv_u8m1(sum, __riscv_vlse8_v_u8m1(p_up_m, (ptrdiff_t)byte_stride, vl), vl);
            sum = __riscv_vadd_vv_u8m1(sum, __riscv_vlse8_v_u8m1(p_up_r, (ptrdiff_t)byte_stride, vl), vl);
            sum = __riscv_vadd_vv_u8m1(sum, __riscv_vlse8_v_u8m1(p_mid_l, (ptrdiff_t)byte_stride, vl), vl);
            sum = __riscv_vadd_vv_u8m1(sum, __riscv_vlse8_v_u8m1(p_mid_m, (ptrdiff_t)byte_stride, vl), vl);
            sum = __riscv_vadd_vv_u8m1(sum, __riscv_vlse8_v_u8m1(p_mid_r, (ptrdiff_t)byte_stride, vl), vl);
            sum = __riscv_vadd_vv_u8m1(sum, __riscv_vlse8_v_u8m1(p_down_l, (ptrdiff_t)byte_stride, vl), vl);
            sum = __riscv_vadd_vv_u8m1(sum, __riscv_vlse8_v_u8m1(p_down_m, (ptrdiff_t)byte_stride, vl), vl);
            sum = __riscv_vadd_vv_u8m1(sum, __riscv_vlse8_v_u8m1(p_down_r, (ptrdiff_t)byte_stride, vl), vl);

            vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
            vuint8m1_t vc = __riscv_vadd_vx_u8m1(vid, (uint8_t)c, vl);
            vuint8m1_t vmix = __riscv_vmul_vx_u8m1(vc, (uint8_t)13u, vl);
            vmix = __riscv_vadd_vx_u8m1(vmix, r_term, vl);

            vuint8m1_t vbyte = __riscv_vxor_vv_u8m1(sum, vmix, vl);

            uint8_t packed[8] = {0};
            __riscv_vse8_v_u8m1(packed, vbyte, vl);
            uint64_t wordv = 0;
            __builtin_memcpy(&wordv, packed, 8);

            int word = ((c - 1) >> 3) & 7;
            blocks[br][word] |= (unsigned long long)wordv;

            c += count;
        }
    }

    for (br = 0; br < block_rows; ++br) {
        for (w = 1; w < 8; ++w) {
            int s = (br + w) & 7;
            blocks[br][w] ^= (blocks[br][w - 1] >> s);
        }
    }
}
