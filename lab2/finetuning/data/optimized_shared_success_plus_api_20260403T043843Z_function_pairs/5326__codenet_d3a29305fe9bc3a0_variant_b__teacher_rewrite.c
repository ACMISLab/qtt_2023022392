/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5326
 * Dataset record id: teacher::codenet_d3a29305fe9bc3a0_variant_b::grounded_direct_v1
 * sample_id: codenet_d3a29305fe9bc3a0_variant_b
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
void smooth_digit_scaled_matrix(const int *src, int *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * stride + c;
            long long mag = src[idx];
            if (mag < 0) {
                mag = -mag;
            }

            int digits = 1;
            while (mag >= 10) {
                digits++;
                mag /= 10;
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            int rr = r0;
            while (rr <= r1) {
                const int *p = src + rr * stride + c0;
                int cc = c0;
                while (cc <= c1) {
                    sum += *p;
                    p++;
                    cc++;
                }
                rr++;
            }

            dst[idx] = sum / digits;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_digit_scaled_matrix(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    if (rows <= 2 || cols <= 2 || src == dst) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * stride + c;
                long long mag = src[idx];
                if (mag < 0) {
                    mag = -mag;
                }

                int digits = 1;
                while (mag >= 10) {
                    digits++;
                    mag /= 10;
                }

                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                int sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    const int *p = src + rr * stride + c0;
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += *p++;
                    }
                }

                dst[idx] = sum / digits;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int idx = c;
        long long mag = src[idx];
        if (mag < 0) {
            mag = -mag;
        }

        int digits = 1;
        while (mag >= 10) {
            digits++;
            mag /= 10;
        }

        int c0 = (c > 0) ? (c - 1) : c;
        int c1 = (c + 1 < cols) ? (c + 1) : c;

        int sum = 0;
        for (int rr = 0; rr <= 1 && rr < rows; ++rr) {
            const int *p = src + rr * stride + c0;
            for (int cc = c0; cc <= c1; ++cc) {
                sum += *p++;
            }
        }
        dst[idx] = sum / digits;
    }

    if (rows > 1) {
        int r = rows - 1;
        const int *src_row = src + r * stride;
        int *dst_row = dst + r * stride;
        for (int c = 0; c < cols; ++c) {
            int idx = c;
            long long mag = src_row[idx];
            if (mag < 0) {
                mag = -mag;
            }

            int digits = 1;
            while (mag >= 10) {
                digits++;
                mag /= 10;
            }

            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int sum = 0;
            for (int rr = r - 1; rr <= r; ++rr) {
                const int *p = src + rr * stride + c0;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += *p++;
                }
            }
            dst_row[idx] = sum / digits;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_above = src + (r - 1) * stride;
        const int *row_curr = src + r * stride;
        const int *row_below = src + (r + 1) * stride;
        int *dst_row = dst + r * stride;

        {
            int idx = r * stride;
            long long mag = src[idx];
            if (mag < 0) {
                mag = -mag;
            }

            int digits = 1;
            while (mag >= 10) {
                digits++;
                mag /= 10;
            }

            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                const int *p = src + rr * stride;
                sum += p[0];
                sum += p[1];
            }
            dst_row[0] = sum / digits;
        }

        size_t c = 1;
        while ((int)c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - (int)c));

            vint32m1_t va_l = __riscv_vle32_v_i32m1(row_above + (int)c - 1, vl);
            vint32m1_t va_m = __riscv_vle32_v_i32m1(row_above + (int)c, vl);
            vint32m1_t va_r = __riscv_vle32_v_i32m1(row_above + (int)c + 1, vl);

            vint32m1_t vc_l = __riscv_vle32_v_i32m1(row_curr + (int)c - 1, vl);
            vint32m1_t vc_m = __riscv_vle32_v_i32m1(row_curr + (int)c, vl);
            vint32m1_t vc_r = __riscv_vle32_v_i32m1(row_curr + (int)c + 1, vl);

            vint32m1_t vb_l = __riscv_vle32_v_i32m1(row_below + (int)c - 1, vl);
            vint32m1_t vb_m = __riscv_vle32_v_i32m1(row_below + (int)c, vl);
            vint32m1_t vb_r = __riscv_vle32_v_i32m1(row_below + (int)c + 1, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(va_l, va_m, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, va_r, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vc_l, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vc_m, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vc_r, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vb_l, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vb_m, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vb_r, vl);

            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vc_m, 31, vl);
            vuint32m1_t vc_u = __riscv_vreinterpret_v_i32m1_u32m1(vc_m);
            vuint32m1_t sign_u = __riscv_vreinterpret_v_i32m1_u32m1(vsign);
            vuint32m1_t mag_u = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vc_u, sign_u, vl), sign_u, vl);

            vuint32m1_t vdigits = __riscv_vmv_v_x_u32m1(1u, vl);
            vbool32_t m;

            m = __riscv_vmsgeu_vx_u32m1_b32(mag_u, 10u, vl);
            vdigits = __riscv_vadd_vx_u32m1_m(m, vdigits, 1u, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag_u, 100u, vl);
            vdigits = __riscv_vadd_vx_u32m1_m(m, vdigits, 1u, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag_u, 1000u, vl);
            vdigits = __riscv_vadd_vx_u32m1_m(m, vdigits, 1u, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag_u, 10000u, vl);
            vdigits = __riscv_vadd_vx_u32m1_m(m, vdigits, 1u, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag_u, 100000u, vl);
            vdigits = __riscv_vadd_vx_u32m1_m(m, vdigits, 1u, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag_u, 1000000u, vl);
            vdigits = __riscv_vadd_vx_u32m1_m(m, vdigits, 1u, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag_u, 10000000u, vl);
            vdigits = __riscv_vadd_vx_u32m1_m(m, vdigits, 1u, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag_u, 100000000u, vl);
            vdigits = __riscv_vadd_vx_u32m1_m(m, vdigits, 1u, vl);
            m = __riscv_vmsgeu_vx_u32m1_b32(mag_u, 1000000000u, vl);
            vdigits = __riscv_vadd_vx_u32m1_m(m, vdigits, 1u, vl);

            vint32m1_t vdigits_i = __riscv_vreinterpret_v_u32m1_i32m1(vdigits);
            vint32m1_t vout = __riscv_vdiv_vv_i32m1(vsum, vdigits_i, vl);
            __riscv_vse32_v_i32m1(dst_row + (int)c, vout, vl);

            c += vl;
        }

        {
            int c_last = cols - 1;
            int idx = r * stride + c_last;
            long long mag = src[idx];
            if (mag < 0) {
                mag = -mag;
            }

            int digits = 1;
            while (mag >= 10) {
                digits++;
                mag /= 10;
            }

            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                const int *p = src + rr * stride + (c_last - 1);
                sum += p[0];
                sum += p[1];
            }
            dst_row[c_last] = sum / digits;
        }
    }
}
