/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5358
 * Dataset record id: teacher::codenet_d53f5eac18197697_variant_b::grounded_direct_v1
 * sample_id: codenet_d53f5eac18197697_variant_b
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
int normalize_blocks_by_local_gcd(const int *src, int *dst, int rows, int cols, int stride)
{
    int even_rows = rows - (rows % 2);
    int even_cols = cols - (cols % 2);
    int i = 0;
    int total = 0;

    while (i < even_rows) {
        int j = 0;
        while (j < even_cols) {
            int base = i * stride + j;
            int v0 = src[base];
            int v1 = src[base + 1];
            int v2 = src[base + stride];
            int v3 = src[base + stride + 1];

            int g = v0 < 0 ? -v0 : v0;
            int t = v1 < 0 ? -v1 : v1;
            while (t != 0) {
                int r = g % t;
                g = t;
                t = r;
            }

            t = v2 < 0 ? -v2 : v2;
            while (t != 0) {
                int r = g % t;
                g = t;
                t = r;
            }

            t = v3 < 0 ? -v3 : v3;
            while (t != 0) {
                int r = g % t;
                g = t;
                t = r;
            }

            if (g == 0) {
                dst[base] = 0;
                dst[base + 1] = 0;
                dst[base + stride] = 0;
                dst[base + stride + 1] = 0;
            } else {
                int out = (v0 + v1 + v2 + v3) / g;
                dst[base] = out;
                dst[base + 1] = out;
                dst[base + stride] = out;
                dst[base + stride + 1] = out;
                total += out;
            }

            j += 2;
        }
        i += 2;
    }

    i = 0;
    while (i < even_rows) {
        int j = even_cols;
        while (j < cols) {
            int idx = i * stride + j;
            dst[idx] = src[idx];
            total += dst[idx];
            j++;
        }
        i++;
    }

    i = even_rows;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int idx = i * stride + j;
            dst[idx] = src[idx];
            total += dst[idx];
            j++;
        }
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int normalize_blocks_by_local_gcd(const int *src, int *dst, int rows, int cols, int stride)
{
    int even_rows = rows - (rows % 2);
    int even_cols = cols - (cols % 2);
    int i = 0;
    int total = 0;
    ptrdiff_t pair_byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

    while (i < even_rows) {
        const int *row0 = src + i * stride;
        const int *row1 = row0 + stride;
        int *drow0 = dst + i * stride;
        int *drow1 = drow0 + stride;
        int blocks = even_cols / 2;
        int b = 0;

        if (blocks > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)blocks);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (b < blocks) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(blocks - b));
                const int *s0 = row0 + 2 * b;
                const int *s1 = row1 + 2 * b;
                int *o0 = drow0 + 2 * b;
                int *o1 = drow1 + 2 * b;

                vint32m1_t v0 = __riscv_vlse32_v_i32m1(s0, pair_byte_stride, vl);
                vint32m1_t v1 = __riscv_vlse32_v_i32m1(s0 + 1, pair_byte_stride, vl);
                vint32m1_t v2 = __riscv_vlse32_v_i32m1(s1, pair_byte_stride, vl);
                vint32m1_t v3 = __riscv_vlse32_v_i32m1(s1 + 1, pair_byte_stride, vl);

                vbool32_t m0 = __riscv_vmslt_vx_i32m1_b32(v0, 0, vl);
                vbool32_t m1 = __riscv_vmslt_vx_i32m1_b32(v1, 0, vl);
                vbool32_t m2 = __riscv_vmslt_vx_i32m1_b32(v2, 0, vl);
                vbool32_t m3 = __riscv_vmslt_vx_i32m1_b32(v3, 0, vl);

                vint32m1_t abs0 = __riscv_vmerge_vvm_i32m1(v0, __riscv_vneg_v_i32m1(v0, vl), m0, vl);
                vint32m1_t abs1 = __riscv_vmerge_vvm_i32m1(v1, __riscv_vneg_v_i32m1(v1, vl), m1, vl);
                vint32m1_t abs2 = __riscv_vmerge_vvm_i32m1(v2, __riscv_vneg_v_i32m1(v2, vl), m2, vl);
                vint32m1_t abs3 = __riscv_vmerge_vvm_i32m1(v3, __riscv_vneg_v_i32m1(v3, vl), m3, vl);

                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t g = abs0;
                vint32m1_t t = abs1;

                while (1) {
                    vbool32_t m = __riscv_vmsne_vx_i32m1_b32(t, 0, vl);
                    if (__riscv_vcpop_m_b32(m, vl) == 0) {
                        break;
                    }
                    vint32m1_t t_safe = __riscv_vmerge_vvm_i32m1(vone, t, m, vl);
                    vint32m1_t r = __riscv_vrem_vv_i32m1(g, t_safe, vl);
                    g = __riscv_vmerge_vvm_i32m1(g, t, m, vl);
                    t = __riscv_vmerge_vvm_i32m1(t, r, m, vl);
                }

                t = abs2;
                while (1) {
                    vbool32_t m = __riscv_vmsne_vx_i32m1_b32(t, 0, vl);
                    if (__riscv_vcpop_m_b32(m, vl) == 0) {
                        break;
                    }
                    vint32m1_t t_safe = __riscv_vmerge_vvm_i32m1(vone, t, m, vl);
                    vint32m1_t r = __riscv_vrem_vv_i32m1(g, t_safe, vl);
                    g = __riscv_vmerge_vvm_i32m1(g, t, m, vl);
                    t = __riscv_vmerge_vvm_i32m1(t, r, m, vl);
                }

                t = abs3;
                while (1) {
                    vbool32_t m = __riscv_vmsne_vx_i32m1_b32(t, 0, vl);
                    if (__riscv_vcpop_m_b32(m, vl) == 0) {
                        break;
                    }
                    vint32m1_t t_safe = __riscv_vmerge_vvm_i32m1(vone, t, m, vl);
                    vint32m1_t r = __riscv_vrem_vv_i32m1(g, t_safe, vl);
                    g = __riscv_vmerge_vvm_i32m1(g, t, m, vl);
                    t = __riscv_vmerge_vvm_i32m1(t, r, m, vl);
                }

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v0, v1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v2, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v3, vl);

                vbool32_t mg = __riscv_vmsne_vx_i32m1_b32(g, 0, vl);
                vint32m1_t g_safe = __riscv_vmerge_vvm_i32m1(vone, g, mg, vl);
                vint32m1_t out_raw = __riscv_vdiv_vv_i32m1(vsum, g_safe, vl);
                vint32m1_t out = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), out_raw, mg, vl);

                __riscv_vsse32_v_i32m1(o0, pair_byte_stride, out, vl);
                __riscv_vsse32_v_i32m1(o0 + 1, pair_byte_stride, out, vl);
                __riscv_vsse32_v_i32m1(o1, pair_byte_stride, out, vl);
                __riscv_vsse32_v_i32m1(o1 + 1, pair_byte_stride, out, vl);

                vacc = __riscv_vadd_vv_i32m1(vacc, out, vl);
                b += (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int partial = 0;
            __riscv_vse32_v_i32m1(&partial, vred, 1);
            total += partial;
        }

        i += 2;
    }

    i = 0;
    while (i < even_rows) {
        int j = even_cols;
        while (j < cols) {
            int idx = i * stride + j;
            dst[idx] = src[idx];
            total += dst[idx];
            j++;
        }
        i++;
    }

    i = even_rows;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int idx = i * stride + j;
            dst[idx] = src[idx];
            total += dst[idx];
            j++;
        }
        i++;
    }

    return total;
}
