/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6138
 * Dataset record id: teacher::codenet_87cb0ced4b004a04_variant_b::whitelist_strict_v1
 * sample_id: codenet_87cb0ced4b004a04_variant_b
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
void lowercase_neighborhood_filter(const char *src, char *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;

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

                    unsigned char ch = (unsigned char)src[rr * stride + cc];
                    if (ch >= 'A' && ch <= 'Z') {
                        ch = (unsigned char)(ch - 'A' + 'a');
                    }

                    sum += (int)ch;
                    ++count;
                }
            }

            unsigned char out_ch = (unsigned char)(sum / count);
            if (out_ch >= 'A' && out_ch <= 'Z') {
                out_ch = (unsigned char)(out_ch - 'A' + 'a');
            }
            dst[r * stride + c] = (char)out_ch;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void lowercase_neighborhood_filter(const char *src, char *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    const unsigned char *s = (const unsigned char *)src;
    unsigned char *d = (unsigned char *)dst;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if ((unsigned)rr >= (unsigned)rows) {
                        continue;
                    }

                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((unsigned)cc >= (unsigned)cols) {
                            continue;
                        }

                        unsigned char ch = s[(ptrdiff_t)rr * stride + cc];
                        if (ch >= (unsigned char)'A' && ch <= (unsigned char)'Z') {
                            ch = (unsigned char)(ch + (unsigned char)('a' - 'A'));
                        }
                        sum += (int)ch;
                        ++count;
                    }
                }

                unsigned char out_ch = (unsigned char)(sum / count);
                if (out_ch >= (unsigned char)'A' && out_ch <= (unsigned char)'Z') {
                    out_ch = (unsigned char)(out_ch + (unsigned char)('a' - 'A'));
                }
                d[(ptrdiff_t)r * stride + c] = out_ch;
            }
        }
        return;
    }

    /* Top row. */
    for (int c = 0; c < cols; ++c) {
        int sum = 0;
        int count = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = dr;
            if ((unsigned)rr >= (unsigned)rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if ((unsigned)cc >= (unsigned)cols) {
                    continue;
                }
                unsigned char ch = s[(ptrdiff_t)rr * stride + cc];
                if (ch >= (unsigned char)'A' && ch <= (unsigned char)'Z') {
                    ch = (unsigned char)(ch + (unsigned char)('a' - 'A'));
                }
                sum += (int)ch;
                ++count;
            }
        }
        unsigned char out_ch = (unsigned char)(sum / count);
        if (out_ch >= (unsigned char)'A' && out_ch <= (unsigned char)'Z') {
            out_ch = (unsigned char)(out_ch + (unsigned char)('a' - 'A'));
        }
        d[c] = out_ch;
    }

    /* Middle rows. */
    for (int r = 1; r < rows - 1; ++r) {
        const unsigned char *rowu = s + (ptrdiff_t)(r - 1) * stride;
        const unsigned char *rowc = s + (ptrdiff_t)r * stride;
        const unsigned char *rowd = s + (ptrdiff_t)(r + 1) * stride;
        unsigned char *out = d + (ptrdiff_t)r * stride;

        /* Left border (c = 0). */
        {
            int c = 0;
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if ((unsigned)cc >= (unsigned)cols) {
                        continue;
                    }
                    unsigned char ch = s[(ptrdiff_t)rr * stride + cc];
                    if (ch >= (unsigned char)'A' && ch <= (unsigned char)'Z') {
                        ch = (unsigned char)(ch + (unsigned char)('a' - 'A'));
                    }
                    sum += (int)ch;
                    ++count;
                }
            }
            unsigned char out_ch = (unsigned char)(sum / count);
            if (out_ch >= (unsigned char)'A' && out_ch <= (unsigned char)'Z') {
                out_ch = (unsigned char)(out_ch + (unsigned char)('a' - 'A'));
            }
            out[0] = out_ch;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)((cols - 1) - c));

            vuint8m1_t u0 = __riscv_vle8_v_u8m1(rowu + (c - 1), vl);
            vuint8m1_t u1 = __riscv_vle8_v_u8m1(rowu + c, vl);
            vuint8m1_t u2 = __riscv_vle8_v_u8m1(rowu + (c + 1), vl);
            vuint8m1_t m0 = __riscv_vle8_v_u8m1(rowc + (c - 1), vl);
            vuint8m1_t m1 = __riscv_vle8_v_u8m1(rowc + c, vl);
            vuint8m1_t m2 = __riscv_vle8_v_u8m1(rowc + (c + 1), vl);
            vuint8m1_t d0 = __riscv_vle8_v_u8m1(rowd + (c - 1), vl);
            vuint8m1_t d1 = __riscv_vle8_v_u8m1(rowd + c, vl);
            vuint8m1_t d2 = __riscv_vle8_v_u8m1(rowd + (c + 1), vl);

            vbool8_t m;
            m = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(u0, (uint8_t)'A', vl),
                                   __riscv_vmsleu_vx_u8m1_b8(u0, (uint8_t)'Z', vl), vl);
            u0 = __riscv_vadd_vx_u8m1_m(m, u0, (uint8_t)('a' - 'A'), vl);
            m = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(u1, (uint8_t)'A', vl),
                                   __riscv_vmsleu_vx_u8m1_b8(u1, (uint8_t)'Z', vl), vl);
            u1 = __riscv_vadd_vx_u8m1_m(m, u1, (uint8_t)('a' - 'A'), vl);
            m = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(u2, (uint8_t)'A', vl),
                                   __riscv_vmsleu_vx_u8m1_b8(u2, (uint8_t)'Z', vl), vl);
            u2 = __riscv_vadd_vx_u8m1_m(m, u2, (uint8_t)('a' - 'A'), vl);

            m = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(m0, (uint8_t)'A', vl),
                                   __riscv_vmsleu_vx_u8m1_b8(m0, (uint8_t)'Z', vl), vl);
            m0 = __riscv_vadd_vx_u8m1_m(m, m0, (uint8_t)('a' - 'A'), vl);
            m = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(m1, (uint8_t)'A', vl),
                                   __riscv_vmsleu_vx_u8m1_b8(m1, (uint8_t)'Z', vl), vl);
            m1 = __riscv_vadd_vx_u8m1_m(m, m1, (uint8_t)('a' - 'A'), vl);
            m = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(m2, (uint8_t)'A', vl),
                                   __riscv_vmsleu_vx_u8m1_b8(m2, (uint8_t)'Z', vl), vl);
            m2 = __riscv_vadd_vx_u8m1_m(m, m2, (uint8_t)('a' - 'A'), vl);

            m = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(d0, (uint8_t)'A', vl),
                                   __riscv_vmsleu_vx_u8m1_b8(d0, (uint8_t)'Z', vl), vl);
            d0 = __riscv_vadd_vx_u8m1_m(m, d0, (uint8_t)('a' - 'A'), vl);
            m = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(d1, (uint8_t)'A', vl),
                                   __riscv_vmsleu_vx_u8m1_b8(d1, (uint8_t)'Z', vl), vl);
            d1 = __riscv_vadd_vx_u8m1_m(m, d1, (uint8_t)('a' - 'A'), vl);
            m = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(d2, (uint8_t)'A', vl),
                                   __riscv_vmsleu_vx_u8m1_b8(d2, (uint8_t)'Z', vl), vl);
            d2 = __riscv_vadd_vx_u8m1_m(m, d2, (uint8_t)('a' - 'A'), vl);

            vuint16m2_t sum16 = __riscv_vwmulu_vx_u16m2(u0, 1, vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(u1, 1, vl), vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(u2, 1, vl), vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(m0, 1, vl), vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(m1, 1, vl), vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(m2, 1, vl), vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(d0, 1, vl), vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(d1, 1, vl), vl);
            sum16 = __riscv_vadd_vv_u16m2(sum16, __riscv_vwmulu_vx_u16m2(d2, 1, vl), vl);

            /* avg = floor(sum16 / 9) for sum16 <= 9*255. */
            vuint32m4_t prod = __riscv_vwmulu_vx_u32m4(sum16, 7282u, vl);
            vuint32m4_t q32 = __riscv_vsrl_vx_u32m4(prod, 16, vl);
            vuint16m2_t avg16 = __riscv_vnsrl_wx_u16m2(q32, 0, vl);
            vuint8m1_t out8 = __riscv_vnsrl_wx_u8m1(avg16, 0, vl);

            m = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(out8, (uint8_t)'A', vl),
                                   __riscv_vmsleu_vx_u8m1_b8(out8, (uint8_t)'Z', vl), vl);
            out8 = __riscv_vadd_vx_u8m1_m(m, out8, (uint8_t)('a' - 'A'), vl);

            __riscv_vse8_v_u8m1(out + c, out8, vl);
            c += (int)vl;
        }

        /* Right border (c = cols - 1). */
        {
            int cc0 = cols - 1;
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = cc0 + dc;
                    if ((unsigned)cc >= (unsigned)cols) {
                        continue;
                    }
                    unsigned char ch = s[(ptrdiff_t)rr * stride + cc];
                    if (ch >= (unsigned char)'A' && ch <= (unsigned char)'Z') {
                        ch = (unsigned char)(ch + (unsigned char)('a' - 'A'));
                    }
                    sum += (int)ch;
                    ++count;
                }
            }
            unsigned char out_ch = (unsigned char)(sum / count);
            if (out_ch >= (unsigned char)'A' && out_ch <= (unsigned char)'Z') {
                out_ch = (unsigned char)(out_ch + (unsigned char)('a' - 'A'));
            }
            out[cc0] = out_ch;
        }
    }

    /* Bottom row. */
    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if ((unsigned)rr >= (unsigned)rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if ((unsigned)cc >= (unsigned)cols) {
                        continue;
                    }
                    unsigned char ch = s[(ptrdiff_t)rr * stride + cc];
                    if (ch >= (unsigned char)'A' && ch <= (unsigned char)'Z') {
                        ch = (unsigned char)(ch + (unsigned char)('a' - 'A'));
                    }
                    sum += (int)ch;
                    ++count;
                }
            }
            unsigned char out_ch = (unsigned char)(sum / count);
            if (out_ch >= (unsigned char)'A' && out_ch <= (unsigned char)'Z') {
                out_ch = (unsigned char)(out_ch + (unsigned char)('a' - 'A'));
            }
            d[(ptrdiff_t)r * stride + c] = out_ch;
        }
    }
}
