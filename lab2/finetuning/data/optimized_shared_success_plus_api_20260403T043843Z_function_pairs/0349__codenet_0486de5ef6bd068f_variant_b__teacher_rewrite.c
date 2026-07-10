/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0349
 * Dataset record id: teacher::codenet_0486de5ef6bd068f_variant_b::grounded_direct_v1
 * sample_id: codenet_0486de5ef6bd068f_variant_b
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
unsigned int block_neighborhood_flip(const unsigned int *src, unsigned int *dst, int rows, int cols, int stride, int total_bits)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols || src == dst) {
        return 0u;
    }

    int bit_cap = (int)(sizeof(unsigned int) * 8u);
    if (total_bits < 1) {
        total_bits = 1;
    } else if (total_bits > bit_cap) {
        total_bits = bit_cap;
    }

    unsigned int flip_mask = 1u;
    for (int i = 1; i < total_bits; ++i) {
        flip_mask += (1u << i);
    }

    unsigned int checksum = 0u;

    for (int br = 0; br < rows; br += 2) {
        int r_stop = br + 2;
        if (r_stop > rows) {
            r_stop = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_stop = bc + 4;
            if (c_stop > cols) {
                c_stop = cols;
            }

            for (int r = br; r < r_stop; ++r) {
                const unsigned int *row = src + r * stride;
                const unsigned int *up = (r > 0) ? (src + (r - 1) * stride) : row;
                const unsigned int *down = (r + 1 < rows) ? (src + (r + 1) * stride) : row;
                unsigned int *out = dst + r * stride;

                for (int c = bc; c < c_stop; ++c) {
                    int cl = (c > 0) ? (c - 1) : c;
                    int cr = (c + 1 < cols) ? (c + 1) : c;

                    unsigned int neighborhood = row[c] + up[c] + down[c] + row[cl] + row[cr];
                    unsigned int value = (neighborhood / 5u) ^ flip_mask;

                    if (((r + c) & 1) == 0) {
                        value ^= (row[c] & (flip_mask >> 1));
                    } else {
                        value ^= ((up[c] ^ down[c]) & (flip_mask >> 2));
                    }

                    out[c] = value;
                    checksum ^= value + (unsigned int)r * 33u + (unsigned int)c * 17u;
                }
            }
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int block_neighborhood_flip(const unsigned int *src, unsigned int *dst, int rows, int cols, int stride, int total_bits)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols || src == dst) {
        return 0u;
    }

    const int bit_cap = (int)(sizeof(unsigned int) * 8u);
    if (total_bits < 1) {
        total_bits = 1;
    } else if (total_bits > bit_cap) {
        total_bits = bit_cap;
    }

    unsigned int flip_mask;
    if (total_bits >= bit_cap) {
        flip_mask = ~0u;
    } else {
        flip_mask = (1u << total_bits) - 1u;
    }

    const unsigned int flip_mask_r1 = flip_mask >> 1;
    const unsigned int flip_mask_r2 = flip_mask >> 2;

    unsigned int checksum = 0u;

    for (int r = 0; r < rows; ++r) {
        const unsigned int *row = src + (ptrdiff_t)r * (ptrdiff_t)stride;
        const unsigned int *up = (r > 0) ? (src + (ptrdiff_t)(r - 1) * (ptrdiff_t)stride) : row;
        const unsigned int *down = (r + 1 < rows) ? (src + (ptrdiff_t)(r + 1) * (ptrdiff_t)stride) : row;
        unsigned int *out = dst + (ptrdiff_t)r * (ptrdiff_t)stride;

        unsigned int neighborhood0 = row[0] + up[0] + down[0] + row[0] + row[(cols > 1) ? 1 : 0];
        unsigned int value0 = (neighborhood0 / 5u) ^ flip_mask;
        if ((r & 1) == 0) {
            value0 ^= (row[0] & flip_mask_r1);
        } else {
            value0 ^= ((up[0] ^ down[0]) & flip_mask_r2);
        }
        out[0] = value0;
        checksum ^= value0 + (unsigned int)r * 33u;

        if (cols == 1) {
            continue;
        }

        int c = 1;
        const int last = cols - 1;
        while (c < last) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(last - c));

            vuint32m1_t vrow = __riscv_vle32_v_u32m1((const uint32_t *)(row + c), vl);
            vuint32m1_t vup = __riscv_vle32_v_u32m1((const uint32_t *)(up + c), vl);
            vuint32m1_t vdown = __riscv_vle32_v_u32m1((const uint32_t *)(down + c), vl);
            vuint32m1_t vleft = __riscv_vle32_v_u32m1((const uint32_t *)(row + (c - 1)), vl);
            vuint32m1_t vright = __riscv_vle32_v_u32m1((const uint32_t *)(row + (c + 1)), vl);

            vuint32m1_t vsum = __riscv_vadd_vv_u32m1(vrow, vup, vl);
            vsum = __riscv_vadd_vv_u32m1(vsum, vdown, vl);
            vsum = __riscv_vadd_vv_u32m1(vsum, vleft, vl);
            vsum = __riscv_vadd_vv_u32m1(vsum, vright, vl);

            vuint32m1_t mul_hi = __riscv_vmulhu_vx_u32m1(vsum, 0xCCCCCCCDu, vl);
            vuint32m1_t vavg = __riscv_vsrl_vx_u32m1(mul_hi, 2, vl);
            vuint32m1_t vval = __riscv_vxor_vx_u32m1(vavg, flip_mask, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vid, 1u, vl);
            uint32_t start_parity = (uint32_t)((r + c) & 1);
            vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vlsb, start_parity, vl);

            vuint32m1_t veven = __riscv_vand_vx_u32m1(vrow, flip_mask_r1, vl);
            vuint32m1_t vodd = __riscv_vxor_vv_u32m1(vup, vdown, vl);
            vodd = __riscv_vand_vx_u32m1(vodd, flip_mask_r2, vl);
            vuint32m1_t vcond = __riscv_vmerge_vvm_u32m1(vodd, veven, meven, vl);
            vval = __riscv_vxor_vv_u32m1(vval, vcond, vl);

            __riscv_vse32_v_u32m1((uint32_t *)(out + c), vval, vl);

            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);
            vuint32m1_t vterm = __riscv_vmul_vx_u32m1(vcol, 17u, vl);
            vterm = __riscv_vadd_vx_u32m1(vterm, (uint32_t)r * 33u, vl);
            vterm = __riscv_vadd_vv_u32m1(vterm, vval, vl);

            vuint32m1_t vx = vterm;
            for (size_t t = 1; t < vl; t <<= 1) {
                vuint32m1_t shifted = __riscv_vslidedown_vx_u32m1(vx, t, vl);
                vx = __riscv_vxor_vv_u32m1(vx, shifted, vl);
            }
            checksum ^= __riscv_vmv_x_s_u32m1_u32(vx);

            c += (int)vl;
        }

        unsigned int neighborhoodL = row[last] + up[last] + down[last] + row[last - 1] + row[last];
        unsigned int valueL = (neighborhoodL / 5u) ^ flip_mask;
        if (((r + last) & 1) == 0) {
            valueL ^= (row[last] & flip_mask_r1);
        } else {
            valueL ^= ((up[last] ^ down[last]) & flip_mask_r2);
        }
        out[last] = valueL;
        checksum ^= valueL + (unsigned int)r * 33u + (unsigned int)last * 17u;
    }

    return checksum;
}
