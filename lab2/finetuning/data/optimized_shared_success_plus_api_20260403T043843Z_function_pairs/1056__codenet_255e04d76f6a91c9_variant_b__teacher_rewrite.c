/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1056
 * Dataset record id: teacher::codenet_255e04d76f6a91c9_variant_b::grounded_direct_v1
 * sample_id: codenet_255e04d76f6a91c9_variant_b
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
void weighted_neighborhood_filter(const int *src, int rows, int cols, int stride, int *dst) {
    int r, c, dr, dc;

    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int center = src[r * stride + c];
            unsigned int ux;
            int digits = 1;
            int sum = 0;
            int count = 0;

            if (center < 0) {
                ux = (unsigned int)(-(center + 1)) + 1u;
            } else {
                ux = (unsigned int)center;
            }

            for (; ux >= 10u; ux /= 10u) {
                ++digits;
            }

            for (dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += src[rr * stride + cc];
                    ++count;
                }
            }

            dst[r * stride + c] = (sum * digits + count / 2) / count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void weighted_neighborhood_filter(const int *src, int rows, int cols, int stride, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int center = src[r * stride + c];
                unsigned int ux;
                int digits = 1;
                int sum = 0;
                int count = 0;

                if (center < 0) {
                    ux = (unsigned int)(-(center + 1)) + 1u;
                } else {
                    ux = (unsigned int)center;
                }
                for (; ux >= 10u; ux /= 10u) {
                    ++digits;
                }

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
                        sum += src[rr * stride + cc];
                        ++count;
                    }
                }

                dst[r * stride + c] = (sum * digits + count / 2) / count;
            }
        }
        return;
    }

    {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            int center = src[r * stride + c];
            unsigned int ux;
            int digits = 1;
            int sum = 0;
            int count = 0;

            if (center < 0) {
                ux = (unsigned int)(-(center + 1)) + 1u;
            } else {
                ux = (unsigned int)center;
            }
            for (; ux >= 10u; ux /= 10u) {
                ++digits;
            }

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
                    sum += src[rr * stride + cc];
                    ++count;
                }
            }

            dst[r * stride + c] = (sum * digits + count / 2) / count;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int center = src[r * stride + c];
            unsigned int ux;
            int digits = 1;
            int sum = 0;
            int count = 0;

            if (center < 0) {
                ux = (unsigned int)(-(center + 1)) + 1u;
            } else {
                ux = (unsigned int)center;
            }
            for (; ux >= 10u; ux /= 10u) {
                ++digits;
            }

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
                    sum += src[rr * stride + cc];
                    ++count;
                }
            }

            dst[r * stride + c] = (sum * digits + count / 2) / count;
        }

        {
            const int *row_above = src + (r - 1) * stride;
            const int *row_curr = src + r * stride;
            const int *row_below = src + (r + 1) * stride;
            int interior = cols - 2;
            int i = 0;
            int dst_base = r * stride;

            while (i < interior) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior - i));
                vint32m1_t a0 = __riscv_vle32_v_i32m1(row_above + i, vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1(row_above + i + 1, vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1(row_above + i + 2, vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1(row_curr + i, vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(row_curr + i + 1, vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(row_curr + i + 2, vl);

                vint32m1_t d0 = __riscv_vle32_v_i32m1(row_below + i, vl);
                vint32m1_t d1 = __riscv_vle32_v_i32m1(row_below + i + 1, vl);
                vint32m1_t d2 = __riscv_vle32_v_i32m1(row_below + i + 2, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(a0, a1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, a2, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, b0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, b1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, b2, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, d0, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, d1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, d2, vl);

                vint32m1_t sign = __riscv_vsra_vx_i32m1(b1, 31, vl);
                vint32m1_t abs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(b1, sign, vl), sign, vl);
                vuint32m1_t abs_u = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);

                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
                m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000000000u, vl);
                digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

                vint32m1_t vout = __riscv_vmul_vv_i32m1(vsum, digits, vl);
                vout = __riscv_vadd_vx_i32m1(vout, 4, vl);
                vout = __riscv_vdiv_vx_i32m1(vout, 9, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + dst_base + i + 1), vout, vl);

                i += (int)vl;
            }
        }

        {
            int c = cols - 1;
            int center = src[r * stride + c];
            unsigned int ux;
            int digits = 1;
            int sum = 0;
            int count = 0;

            if (center < 0) {
                ux = (unsigned int)(-(center + 1)) + 1u;
            } else {
                ux = (unsigned int)center;
            }
            for (; ux >= 10u; ux /= 10u) {
                ++digits;
            }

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
                    sum += src[rr * stride + cc];
                    ++count;
                }
            }

            dst[r * stride + c] = (sum * digits + count / 2) / count;
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int center = src[r * stride + c];
            unsigned int ux;
            int digits = 1;
            int sum = 0;
            int count = 0;

            if (center < 0) {
                ux = (unsigned int)(-(center + 1)) + 1u;
            } else {
                ux = (unsigned int)center;
            }
            for (; ux >= 10u; ux /= 10u) {
                ++digits;
            }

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
                    sum += src[rr * stride + cc];
                    ++count;
                }
            }

            dst[r * stride + c] = (sum * digits + count / 2) / count;
        }
    }
}
