/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3787
 * Dataset record id: teacher::codenet_9180940dbf8b7ded_variant_b::grounded_direct_v1
 * sample_id: codenet_9180940dbf8b7ded_variant_b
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
int lowercase_block_filter(const char *src, char *dst, int rows, int cols, int stride, int *block_avg, int block_stride)
{
    int converted = 0;

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 2) {
            int sum = 0;
            int count = 0;

            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    char ch = src[r * stride + c];
                    if (ch >= 'A' && ch <= 'Z') {
                        ch = (char)(ch + ('a' - 'A'));
                    }
                    sum += (unsigned char)ch;
                    ++count;
                }
            }

            int avg = (count > 0) ? (sum / count) : 0;
            if (block_avg != 0) {
                block_avg[(br / 2) * block_stride + (bc / 2)] = avg;
            }

            for (int r = br; r < br + 2 && r < rows; ++r) {
                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    char raw = src[r * stride + c];
                    char low = raw;

                    if (low >= 'A' && low <= 'Z') {
                        low = (char)(low + ('a' - 'A'));
                        ++converted;
                    }

                    int blended = ((int)(unsigned char)low + avg) / 2;
                    if (blended < 0) blended = 0;
                    if (blended > 255) blended = 255;
                    dst[r * stride + c] = (char)blended;
                }
            }
        }
    }

    return converted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lowercase_block_filter(const char *src, char *dst, int rows, int cols, int stride, int *block_avg,
                           int block_stride)
{
    if (stride < cols) {
        int converted = 0;

        for (int br = 0; br < rows; br += 2) {
            for (int bc = 0; bc < cols; bc += 2) {
                int sum = 0;
                int count = 0;

                for (int r = br; r < br + 2 && r < rows; ++r) {
                    for (int c = bc; c < bc + 2 && c < cols; ++c) {
                        char ch = src[r * stride + c];
                        if (ch >= 'A' && ch <= 'Z') {
                            ch = (char)(ch + ('a' - 'A'));
                        }
                        sum += (unsigned char)ch;
                        ++count;
                    }
                }

                int avg = (count > 0) ? (sum / count) : 0;
                if (block_avg != 0) {
                    block_avg[(br / 2) * block_stride + (bc / 2)] = avg;
                }

                for (int r = br; r < br + 2 && r < rows; ++r) {
                    for (int c = bc; c < bc + 2 && c < cols; ++c) {
                        char raw = src[r * stride + c];
                        char low = raw;

                        if (low >= 'A' && low <= 'Z') {
                            low = (char)(low + ('a' - 'A'));
                            ++converted;
                        }

                        int blended = ((int)(unsigned char)low + avg) / 2;
                        if (blended < 0) blended = 0;
                        if (blended > 255) blended = 255;
                        dst[r * stride + c] = (char)blended;
                    }
                }
            }
        }

        return converted;
    }

    int converted_scalar = 0;

    size_t vlmax32 = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m4_t vconverted = __riscv_vmv_v_x_u32m4(0, vlmax32);

    for (int br = 0; br < rows; br += 2) {
        int r0 = br;
        int r1 = br + 1;

        if (r1 < rows) {
            const uint8_t *s0 = (const uint8_t *)(src + (ptrdiff_t)r0 * stride);
            const uint8_t *s1 = (const uint8_t *)(src + (ptrdiff_t)r1 * stride);
            uint8_t *d0 = (uint8_t *)(dst + (ptrdiff_t)r0 * stride);
            uint8_t *d1 = (uint8_t *)(dst + (ptrdiff_t)r1 * stride);

            int full_blocks = cols >> 1;
            int *avg_row = (block_avg != 0) ? (block_avg + (br >> 1) * block_stride) : (int *)0;

            for (int b = 0; b < full_blocks; ) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(full_blocks - b));
                ptrdiff_t stride2 = 2;

                const uint8_t *base0 = s0 + (ptrdiff_t)b * 2;
                const uint8_t *base1 = s1 + (ptrdiff_t)b * 2;

                vuint8m1_t raw00 = __riscv_vlse8_v_u8m1(base0, stride2, vl);
                vuint8m1_t raw01 = __riscv_vlse8_v_u8m1(base0 + 1, stride2, vl);
                vuint8m1_t raw10 = __riscv_vlse8_v_u8m1(base1, stride2, vl);
                vuint8m1_t raw11 = __riscv_vlse8_v_u8m1(base1 + 1, stride2, vl);

                vuint8m1_t t00 = __riscv_vsub_vx_u8m1(raw00, (uint8_t)'A', vl);
                vuint8m1_t t01 = __riscv_vsub_vx_u8m1(raw01, (uint8_t)'A', vl);
                vuint8m1_t t10 = __riscv_vsub_vx_u8m1(raw10, (uint8_t)'A', vl);
                vuint8m1_t t11 = __riscv_vsub_vx_u8m1(raw11, (uint8_t)'A', vl);

                vbool8_t m00 = __riscv_vmsleu_vx_u8m1_b8(t00, (uint8_t)('Z' - 'A'), vl);
                vbool8_t m01 = __riscv_vmsleu_vx_u8m1_b8(t01, (uint8_t)('Z' - 'A'), vl);
                vbool8_t m10 = __riscv_vmsleu_vx_u8m1_b8(t10, (uint8_t)('Z' - 'A'), vl);
                vbool8_t m11 = __riscv_vmsleu_vx_u8m1_b8(t11, (uint8_t)('Z' - 'A'), vl);

                vuint8m1_t add32_00 = __riscv_vadd_vx_u8m1(raw00, (uint8_t)('a' - 'A'), vl);
                vuint8m1_t add32_01 = __riscv_vadd_vx_u8m1(raw01, (uint8_t)('a' - 'A'), vl);
                vuint8m1_t add32_10 = __riscv_vadd_vx_u8m1(raw10, (uint8_t)('a' - 'A'), vl);
                vuint8m1_t add32_11 = __riscv_vadd_vx_u8m1(raw11, (uint8_t)('a' - 'A'), vl);

                vuint8m1_t low00 = __riscv_vmerge_vvm_u8m1(raw00, add32_00, m00, vl);
                vuint8m1_t low01 = __riscv_vmerge_vvm_u8m1(raw01, add32_01, m01, vl);
                vuint8m1_t low10 = __riscv_vmerge_vvm_u8m1(raw10, add32_10, m10, vl);
                vuint8m1_t low11 = __riscv_vmerge_vvm_u8m1(raw11, add32_11, m11, vl);

                vuint32m4_t zero32 = __riscv_vmv_v_x_u32m4(0, vl);
                vuint32m4_t one32 = __riscv_vmv_v_x_u32m4(1, vl);
                vconverted = __riscv_vadd_vv_u32m4(vconverted, __riscv_vmerge_vvm_u32m4(zero32, one32, m00, vl), vl);
                vconverted = __riscv_vadd_vv_u32m4(vconverted, __riscv_vmerge_vvm_u32m4(zero32, one32, m01, vl), vl);
                vconverted = __riscv_vadd_vv_u32m4(vconverted, __riscv_vmerge_vvm_u32m4(zero32, one32, m10, vl), vl);
                vconverted = __riscv_vadd_vv_u32m4(vconverted, __riscv_vmerge_vvm_u32m4(zero32, one32, m11, vl), vl);

                vuint16m2_t sum0 = __riscv_vwaddu_vv_u16m2(low00, low01, vl);
                vuint16m2_t sum1 = __riscv_vwaddu_vv_u16m2(low10, low11, vl);
                vuint16m2_t sum16 = __riscv_vadd_vv_u16m2(sum0, sum1, vl);
                vuint8m1_t avg8 = __riscv_vnsrl_wx_u8m1(sum16, 2, vl);

                if (avg_row != 0) {
                    vuint32m4_t sum32 = __riscv_vwaddu_vv_u32m4(sum0, sum1, vl);
                    vuint32m4_t avg32 = __riscv_vsrl_vx_u32m4(sum32, 2, vl);
                    __riscv_vse32_v_u32m4((uint32_t *)(avg_row + b), avg32, vl);
                }

                vuint8m1_t and00 = __riscv_vand_vv_u8m1(low00, avg8, vl);
                vuint8m1_t and01 = __riscv_vand_vv_u8m1(low01, avg8, vl);
                vuint8m1_t and10 = __riscv_vand_vv_u8m1(low10, avg8, vl);
                vuint8m1_t and11 = __riscv_vand_vv_u8m1(low11, avg8, vl);

                vuint8m1_t xor00 = __riscv_vxor_vv_u8m1(low00, avg8, vl);
                vuint8m1_t xor01 = __riscv_vxor_vv_u8m1(low01, avg8, vl);
                vuint8m1_t xor10 = __riscv_vxor_vv_u8m1(low10, avg8, vl);
                vuint8m1_t xor11 = __riscv_vxor_vv_u8m1(low11, avg8, vl);

                vuint8m1_t shr00 = __riscv_vsrl_vx_u8m1(xor00, 1, vl);
                vuint8m1_t shr01 = __riscv_vsrl_vx_u8m1(xor01, 1, vl);
                vuint8m1_t shr10 = __riscv_vsrl_vx_u8m1(xor10, 1, vl);
                vuint8m1_t shr11 = __riscv_vsrl_vx_u8m1(xor11, 1, vl);

                vuint8m1_t out00 = __riscv_vadd_vv_u8m1(and00, shr00, vl);
                vuint8m1_t out01 = __riscv_vadd_vv_u8m1(and01, shr01, vl);
                vuint8m1_t out10 = __riscv_vadd_vv_u8m1(and10, shr10, vl);
                vuint8m1_t out11 = __riscv_vadd_vv_u8m1(and11, shr11, vl);

                __riscv_vsse8_v_u8m1(d0 + (ptrdiff_t)b * 2, stride2, out00, vl);
                __riscv_vsse8_v_u8m1(d0 + (ptrdiff_t)b * 2 + 1, stride2, out01, vl);
                __riscv_vsse8_v_u8m1(d1 + (ptrdiff_t)b * 2, stride2, out10, vl);
                __riscv_vsse8_v_u8m1(d1 + (ptrdiff_t)b * 2 + 1, stride2, out11, vl);

                b += (int)vl;
            }

            for (int bc = full_blocks * 2; bc < cols; bc += 2) {
                int sum = 0;
                int count = 0;
                unsigned char low00 = (unsigned char)src[r0 * stride + bc];
                unsigned char low10 = (unsigned char)src[r1 * stride + bc];

                if (low00 >= 'A' && low00 <= 'Z') {
                    low00 = (unsigned char)(low00 + ('a' - 'A'));
                }
                if (low10 >= 'A' && low10 <= 'Z') {
                    low10 = (unsigned char)(low10 + ('a' - 'A'));
                }
                sum += (int)low00;
                sum += (int)low10;
                count = 2;

                int avg = sum / count;
                if (block_avg != 0) {
                    block_avg[(br / 2) * block_stride + (bc / 2)] = avg;
                }

                unsigned char raw0 = (unsigned char)src[r0 * stride + bc];
                unsigned char raw1 = (unsigned char)src[r1 * stride + bc];

                unsigned char out0 = raw0;
                if (out0 >= 'A' && out0 <= 'Z') {
                    out0 = (unsigned char)(out0 + ('a' - 'A'));
                    ++converted_scalar;
                }
                unsigned char out1 = raw1;
                if (out1 >= 'A' && out1 <= 'Z') {
                    out1 = (unsigned char)(out1 + ('a' - 'A'));
                    ++converted_scalar;
                }

                dst[r0 * stride + bc] = (char)(((int)out0 + avg) / 2);
                dst[r1 * stride + bc] = (char)(((int)out1 + avg) / 2);
            }
        } else {
            for (int bc = 0; bc < cols; bc += 2) {
                int sum = 0;
                int count = 0;

                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    unsigned char ch = (unsigned char)src[r0 * stride + c];
                    if (ch >= 'A' && ch <= 'Z') {
                        ch = (unsigned char)(ch + ('a' - 'A'));
                    }
                    sum += (int)ch;
                    ++count;
                }

                int avg = (count > 0) ? (sum / count) : 0;
                if (block_avg != 0) {
                    block_avg[(br / 2) * block_stride + (bc / 2)] = avg;
                }

                for (int c = bc; c < bc + 2 && c < cols; ++c) {
                    unsigned char raw = (unsigned char)src[r0 * stride + c];
                    unsigned char low = raw;

                    if (low >= 'A' && low <= 'Z') {
                        low = (unsigned char)(low + ('a' - 'A'));
                        ++converted_scalar;
                    }

                    dst[r0 * stride + c] = (char)(((int)low + avg) / 2);
                }
            }
        }
    }

    uint32_t lane_counts[vlmax32];
    __riscv_vse32_v_u32m4(lane_counts, vconverted, vlmax32);
    uint64_t converted = (uint64_t)converted_scalar;
    for (size_t i = 0; i < vlmax32; ++i) {
        converted += lane_counts[i];
    }

    return (int)converted;
}
