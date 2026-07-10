/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4962
 * Dataset record id: teacher::codenet_c21a183f4744e940_variant_b::grounded_direct_v1
 * sample_id: codenet_c21a183f4744e940_variant_b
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
int compute_digit_window_energy(const int *src, int rows, int cols, int src_stride,
                                int radius, int *dst, int dst_stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0 ||
        src_stride < cols || dst_stride < cols) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int acc = 0;
            int rr = r - radius;
            while (rr <= r + radius) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - radius;
                    while (cc <= c + radius) {
                        if (cc >= 0 && cc < cols) {
                            int dr = rr - r;
                            int dc = cc - c;
                            if (dr < 0) dr = -dr;
                            if (dc < 0) dc = -dc;
                            int chebyshev = (dr > dc) ? dr : dc;
                            int weight = radius + 1 - chebyshev;

                            int v = src[rr * src_stride + cc];
                            unsigned int u = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;

                            int digits = 1;
                            while (u >= 10u) {
                                u /= 10u;
                                digits++;
                            }

                            acc += digits * weight;
                        }
                        cc++;
                    }
                }
                rr++;
            }
            dst[r * dst_stride + c] = acc;
            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_digit_window_energy(const int *src, int rows, int cols, int src_stride, int radius, int *dst, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0 || src_stride < cols || dst_stride < cols) {
        return -1;
    }

    const int weight_base = radius + 1;
    int inner_start = radius;
    int inner_end = cols - radius;
    if (inner_end < inner_start) {
        inner_start = 0;
        inner_end = 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *dst_row = dst + r * dst_stride;
        for (int c = 0; c < inner_start; ++c) {
            int acc = 0;
            for (int rr = r - radius; rr <= r + radius; ++rr) {
                if ((unsigned int)rr >= (unsigned int)rows) {
                    continue;
                }
                int dr = rr - r;
                if (dr < 0) {
                    dr = -dr;
                }
                const int *src_row = src + rr * src_stride;
                for (int cc = c - radius; cc <= c + radius; ++cc) {
                    if ((unsigned int)cc >= (unsigned int)cols) {
                        continue;
                    }
                    int dc = cc - c;
                    if (dc < 0) {
                        dc = -dc;
                    }
                    int chebyshev = dr > dc ? dr : dc;
                    int weight = weight_base - chebyshev;
                    int v = src_row[cc];
                    unsigned int u = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
                    int digits = 1;
                    digits += (u >= 10u);
                    digits += (u >= 100u);
                    digits += (u >= 1000u);
                    digits += (u >= 10000u);
                    digits += (u >= 100000u);
                    digits += (u >= 1000000u);
                    digits += (u >= 10000000u);
                    digits += (u >= 100000000u);
                    digits += (u >= 1000000000u);
                    acc += digits * weight;
                }
            }
            dst_row[c] = acc;
        }

        int c = inner_start;
        while (c < inner_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r - radius; rr <= r + radius; ++rr) {
                if ((unsigned int)rr >= (unsigned int)rows) {
                    continue;
                }

                int dr = rr - r;
                if (dr < 0) {
                    dr = -dr;
                }
                const int *src_row = src + rr * src_stride;

                for (int dcol = -radius; dcol <= radius; ++dcol) {
                    int adc = dcol < 0 ? -dcol : dcol;
                    int chebyshev = dr > adc ? dr : adc;
                    int weight = weight_base - chebyshev;
                    if (weight <= 0) {
                        continue;
                    }

                    const int *src_ptr = src_row + c + dcol;
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(src_ptr, vl);
                    vint32m1_t vsign = __riscv_vsra_vx_i32m1(vsrc, 31, vl);
                    vint32m1_t vx = __riscv_vxor_vv_i32m1(vsrc, vsign, vl);
                    vint32m1_t vabs = __riscv_vsub_vv_i32m1(vx, vsign, vl);
                    vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(vabs);

                    vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
                    vbool32_t m;
                    m = __riscv_vmsgeu_vx_u32m1_b32(u, 10u, vl);
                    vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(u, 100u, vl);
                    vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000u, vl);
                    vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000u, vl);
                    vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000u, vl);
                    vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000u, vl);
                    vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(u, 10000000u, vl);
                    vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(u, 100000000u, vl);
                    vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);
                    m = __riscv_vmsgeu_vx_u32m1_b32(u, 1000000000u, vl);
                    vdigits = __riscv_vadd_vx_i32m1_m(m, vdigits, 1, vl);

                    vint32m1_t vcontrib = __riscv_vmul_vx_i32m1(vdigits, weight, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
                }
            }

            __riscv_vse32_v_i32m1(dst_row + c, vacc, vl);
            c += (int)vl;
        }

        for (int cc = inner_end; cc < cols; ++cc) {
            int acc = 0;
            for (int rr = r - radius; rr <= r + radius; ++rr) {
                if ((unsigned int)rr >= (unsigned int)rows) {
                    continue;
                }
                int dr = rr - r;
                if (dr < 0) {
                    dr = -dr;
                }
                const int *src_row = src + rr * src_stride;
                for (int ccc = cc - radius; ccc <= cc + radius; ++ccc) {
                    if ((unsigned int)ccc >= (unsigned int)cols) {
                        continue;
                    }
                    int dc = ccc - cc;
                    if (dc < 0) {
                        dc = -dc;
                    }
                    int chebyshev = dr > dc ? dr : dc;
                    int weight = weight_base - chebyshev;
                    int v = src_row[ccc];
                    unsigned int u = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
                    int digits = 1;
                    digits += (u >= 10u);
                    digits += (u >= 100u);
                    digits += (u >= 1000u);
                    digits += (u >= 10000u);
                    digits += (u >= 100000u);
                    digits += (u >= 1000000u);
                    digits += (u >= 10000000u);
                    digits += (u >= 100000000u);
                    digits += (u >= 1000000000u);
                    acc += digits * weight;
                }
            }
            dst_row[cc] = acc;
        }
    }

    return 0;
}
