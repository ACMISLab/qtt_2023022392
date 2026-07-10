/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2620
 * Dataset record id: teacher::codenet_5f43c6728c797675_variant_b::grounded_direct_v1
 * sample_id: codenet_5f43c6728c797675_variant_b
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
void normalize_ascii_boxsum_3x3(const unsigned char *src, unsigned int *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    const int tile = 16;
    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    unsigned int sum = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }

                            unsigned char v = src[rr * stride + cc];
                            if (v >= 'A' && v <= 'Z') {
                                v = (unsigned char)(v + ('a' - 'A'));
                            }
                            sum += (unsigned int)v;
                        }
                    }

                    dst[r * stride + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalize_ascii_boxsum_3x3(const unsigned char *src, unsigned int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                unsigned int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        unsigned char v = src[rr * stride + cc];
                        if (v >= 'A' && v <= 'Z') {
                            v = (unsigned char)(v + ('a' - 'A'));
                        }
                        sum += (unsigned int)v;
                    }
                }
                dst[r * stride + c] = sum;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        unsigned int sum = 0;
        for (int dr = 0; dr <= 1; ++dr) {
            const unsigned char *row = src + dr * stride;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                unsigned char v = row[cc];
                if (v >= 'A' && v <= 'Z') {
                    v = (unsigned char)(v + ('a' - 'A'));
                }
                sum += (unsigned int)v;
            }
        }
        dst[c] = sum;
    }

    {
        const int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            unsigned int sum = 0;
            for (int dr = -1; dr <= 0; ++dr) {
                const unsigned char *row = src + (r + dr) * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    unsigned char v = row[cc];
                    if (v >= 'A' && v <= 'Z') {
                        v = (unsigned char)(v + ('a' - 'A'));
                    }
                    sum += (unsigned int)v;
                }
            }
            dst[r * stride + c] = sum;
        }
    }

    const uint8_t lo_a = (uint8_t)'A';
    const uint8_t hi_z = (uint8_t)'Z';
    const uint8_t diff = (uint8_t)('a' - 'A');

    for (int r = 1; r < rows - 1; ++r) {
        const int row_base = r * stride;

        for (int c_edge = 0; c_edge < cols; c_edge += (cols - 1)) {
            const int c = c_edge;
            unsigned int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const unsigned char *row = src + (r + dr) * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    unsigned char v = row[cc];
                    if (v >= 'A' && v <= 'Z') {
                        v = (unsigned char)(v + ('a' - 'A'));
                    }
                    sum += (unsigned int)v;
                }
            }
            dst[row_base + c] = sum;
        }

        const unsigned char *row_m1 = src + (r - 1) * stride;
        const unsigned char *row_0 = src + r * stride;
        const unsigned char *row_p1 = src + (r + 1) * stride;
        unsigned int *dst_row = dst + row_base;

        int c = 1;
        const int end = cols - 1;
        while (c < end) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(end - c));

            vuint8m1_t v0 = __riscv_vle8_v_u8m1(row_m1 + c - 1, vl);
            vuint8m1_t v1 = __riscv_vle8_v_u8m1(row_m1 + c, vl);
            vuint8m1_t v2 = __riscv_vle8_v_u8m1(row_m1 + c + 1, vl);
            vuint8m1_t v3 = __riscv_vle8_v_u8m1(row_0 + c - 1, vl);
            vuint8m1_t v4 = __riscv_vle8_v_u8m1(row_0 + c, vl);
            vuint8m1_t v5 = __riscv_vle8_v_u8m1(row_0 + c + 1, vl);
            vuint8m1_t v6 = __riscv_vle8_v_u8m1(row_p1 + c - 1, vl);
            vuint8m1_t v7 = __riscv_vle8_v_u8m1(row_p1 + c, vl);
            vuint8m1_t v8 = __riscv_vle8_v_u8m1(row_p1 + c + 1, vl);

            vbool8_t m0 = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v0, lo_a, vl), __riscv_vmsleu_vx_u8m1_b8(v0, hi_z, vl), vl);
            v0 = __riscv_vmerge_vvm_u8m1(v0, __riscv_vadd_vx_u8m1(v0, diff, vl), m0, vl);
            vbool8_t m1 = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v1, lo_a, vl), __riscv_vmsleu_vx_u8m1_b8(v1, hi_z, vl), vl);
            v1 = __riscv_vmerge_vvm_u8m1(v1, __riscv_vadd_vx_u8m1(v1, diff, vl), m1, vl);
            vbool8_t m2 = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v2, lo_a, vl), __riscv_vmsleu_vx_u8m1_b8(v2, hi_z, vl), vl);
            v2 = __riscv_vmerge_vvm_u8m1(v2, __riscv_vadd_vx_u8m1(v2, diff, vl), m2, vl);
            vbool8_t m3 = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v3, lo_a, vl), __riscv_vmsleu_vx_u8m1_b8(v3, hi_z, vl), vl);
            v3 = __riscv_vmerge_vvm_u8m1(v3, __riscv_vadd_vx_u8m1(v3, diff, vl), m3, vl);
            vbool8_t m4 = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v4, lo_a, vl), __riscv_vmsleu_vx_u8m1_b8(v4, hi_z, vl), vl);
            v4 = __riscv_vmerge_vvm_u8m1(v4, __riscv_vadd_vx_u8m1(v4, diff, vl), m4, vl);
            vbool8_t m5 = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v5, lo_a, vl), __riscv_vmsleu_vx_u8m1_b8(v5, hi_z, vl), vl);
            v5 = __riscv_vmerge_vvm_u8m1(v5, __riscv_vadd_vx_u8m1(v5, diff, vl), m5, vl);
            vbool8_t m6 = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v6, lo_a, vl), __riscv_vmsleu_vx_u8m1_b8(v6, hi_z, vl), vl);
            v6 = __riscv_vmerge_vvm_u8m1(v6, __riscv_vadd_vx_u8m1(v6, diff, vl), m6, vl);
            vbool8_t m7 = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v7, lo_a, vl), __riscv_vmsleu_vx_u8m1_b8(v7, hi_z, vl), vl);
            v7 = __riscv_vmerge_vvm_u8m1(v7, __riscv_vadd_vx_u8m1(v7, diff, vl), m7, vl);
            vbool8_t m8 = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(v8, lo_a, vl), __riscv_vmsleu_vx_u8m1_b8(v8, hi_z, vl), vl);
            v8 = __riscv_vmerge_vvm_u8m1(v8, __riscv_vadd_vx_u8m1(v8, diff, vl), m8, vl);

            vuint16m2_t s0 = __riscv_vzext_vf2_u16m2(v0, vl);
            vuint16m2_t s1 = __riscv_vzext_vf2_u16m2(v1, vl);
            vuint16m2_t s2 = __riscv_vzext_vf2_u16m2(v2, vl);
            vuint16m2_t s3 = __riscv_vzext_vf2_u16m2(v3, vl);
            vuint16m2_t s4 = __riscv_vzext_vf2_u16m2(v4, vl);
            vuint16m2_t s5 = __riscv_vzext_vf2_u16m2(v5, vl);
            vuint16m2_t s6 = __riscv_vzext_vf2_u16m2(v6, vl);
            vuint16m2_t s7 = __riscv_vzext_vf2_u16m2(v7, vl);
            vuint16m2_t s8 = __riscv_vzext_vf2_u16m2(v8, vl);

            vuint16m2_t sum16 = __riscv_vadd_vv_u16m2(s0, s1, vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, s2, vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, s3, vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, s4, vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, s5, vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, s6, vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, s7, vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, s8, vl);

            vuint32m4_t sum32 = __riscv_vzext_vf2_u32m4(sum16, vl);
            __riscv_vse32_v_u32m4((uint32_t *)(dst_row + c), sum32, vl);

            c += (int)vl;
        }
    }
}
