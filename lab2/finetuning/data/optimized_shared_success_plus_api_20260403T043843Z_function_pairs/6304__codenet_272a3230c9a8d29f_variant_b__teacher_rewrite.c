/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6304
 * Dataset record id: teacher::codenet_272a3230c9a8d29f_variant_b::skeleton_first_v1
 * sample_id: codenet_272a3230c9a8d29f_variant_b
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
void decode_companded_grid(const unsigned char *codes, int *dst, int rows, int cols, int dst_stride)
{
    for (int br = 0; br < rows; br += 4) {
        int br_end = br + 4;
        if (br_end > rows) {
            br_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int bc_end = bc + 4;
            if (bc_end > cols) {
                bc_end = cols;
            }

            int block_mix = ((br >> 2) + (bc >> 2)) & 3;

            for (int r = br; r < br_end; ++r) {
                int src_row = r * cols;
                int dst_row = r * dst_stride;

                for (int c = bc; c < bc_end; ++c) {
                    unsigned char v = codes[src_row + c];
                    v ^= (unsigned char)(0xD5 ^ (block_mix << 1));

                    int sign = (v & 0x80) ? -1 : 1;
                    int level = (v >> 4) & 0x07;
                    int mag = ((int)(v & 0x0F) << 3) + 4;

                    if (level != 0) {
                        mag += 0x40;
                    }
                    if (level > 1) {
                        mag <<= (level - 1);
                    }

                    int up = (r > 0) ? dst[(r - 1) * dst_stride + c] : 0;
                    int left = (c > 0) ? dst[dst_row + c - 1] : 0;
                    int up_left = (r > 0 && c > 0) ? dst[(r - 1) * dst_stride + c - 1] : 0;

                    dst[dst_row + c] = sign * mag + ((up + left - up_left) >> 2);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void decode_companded_grid(const unsigned char *codes, int *dst, int rows, int cols, int dst_stride)
{
    for (int br = 0; br < rows; br += 4) {
        int br_end = br + 4;
        if (br_end > rows) {
            br_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int bc_end = bc + 4;
            if (bc_end > cols) {
                bc_end = cols;
            }

            int block_mix = ((br >> 2) + (bc >> 2)) & 3;
            unsigned int mix_xor = 0xD5u ^ ((unsigned int)block_mix << 1);

            for (int r = br; r < br_end; ++r) {
                int src_row = r * cols;
                int dst_row = r * dst_stride;
                const int *up_row = (r > 0) ? (dst + (r - 1) * dst_stride) : (const int *)0;

                int c = bc;
                int left = (bc > 0) ? dst[dst_row + bc - 1] : 0;
                while (c < bc_end) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)(bc_end - c));

                    vuint8m1_t codev = __riscv_vle8_v_u8m1(codes + src_row + c, vl);
                    codev = __riscv_vxor_vx_u8m1(codev, (unsigned char)mix_xor, vl);

                    vuint8m1_t sign8 = __riscv_vand_vx_u8m1(codev, 0x80u, vl);
                    vbool8_t negmask = __riscv_vmsne_vx_u8m1_b8(sign8, 0, vl);

                    vuint8m1_t level8 = __riscv_vand_vx_u8m1(__riscv_vsrl_vx_u8m1(codev, 4, vl), 0x07u, vl);
                    vuint8m1_t nib8 = __riscv_vand_vx_u8m1(codev, 0x0Fu, vl);

                    vuint32m4_t level = __riscv_vzext_vf4_u32m4(level8, vl);
                    vuint32m4_t mag = __riscv_vadd_vx_u32m4(__riscv_vsll_vx_u32m4(__riscv_vzext_vf4_u32m4(nib8, vl), 3, vl),
                                                            4u,
                                                            vl);

                    vbool8_t lvl_ne0 = __riscv_vmsne_vx_u32m4_b8(level, 0u, vl);
                    mag = __riscv_vadd_vx_u32m4_m(lvl_ne0, mag, 0x40u, vl);

                    vbool8_t lvl_gt1 = __riscv_vmsgtu_vx_u32m4_b8(level, 1u, vl);
                    vuint32m4_t shift = __riscv_vsub_vx_u32m4(level, 1u, vl);
                    vuint32m4_t mag_shifted = __riscv_vsll_vv_u32m4(mag, shift, vl);
                    mag = __riscv_vmerge_vvm_u32m4(mag, mag_shifted, lvl_gt1, vl);

                    vint32m4_t mag_i = __riscv_vreinterpret_v_u32m4_i32m4(mag);
                    vint32m4_t neg_mag_i = __riscv_vsub_vv_i32m4(__riscv_vmv_v_x_i32m4(0, vl), mag_i, vl);
                    vint32m4_t decodedv = __riscv_vmerge_vvm_i32m4(mag_i, neg_mag_i, negmask, vl);

                    vint32m4_t upv;
                    vint32m4_t uplv;
                    if (r > 0) {
                        upv = __riscv_vle32_v_i32m4(up_row + c, vl);
                        int up_left0 = (c > 0) ? up_row[c - 1] : 0;
                        uplv = __riscv_vslide1up_vx_i32m4(upv, up_left0, vl);
                    } else {
                        upv = __riscv_vmv_v_x_i32m4(0, vl);
                        uplv = __riscv_vmv_v_x_i32m4(0, vl);
                    }
                    vint32m4_t deltav = __riscv_vsub_vv_i32m4(upv, uplv, vl);

                    vint32m4_t prev = __riscv_vmv_v_x_i32m4(left, vl);
                    vint32m4_t outv =
                        __riscv_vadd_vv_i32m4(decodedv, __riscv_vsra_vx_i32m4(__riscv_vadd_vv_i32m4(deltav, prev, vl), 2, vl), vl);
                    for (size_t iter = 1; iter < vl; ++iter) {
                        prev = __riscv_vslide1up_vx_i32m4(outv, left, vl);
                        outv = __riscv_vadd_vv_i32m4(decodedv,
                                                     __riscv_vsra_vx_i32m4(__riscv_vadd_vv_i32m4(deltav, prev, vl), 2, vl),
                                                     vl);
                    }

                    __riscv_vse32_v_i32m4(dst + dst_row + c, outv, vl);
                    left = dst[dst_row + c + (int)vl - 1];
                    c += (int)vl;
                }
            }
        }
    }
}
