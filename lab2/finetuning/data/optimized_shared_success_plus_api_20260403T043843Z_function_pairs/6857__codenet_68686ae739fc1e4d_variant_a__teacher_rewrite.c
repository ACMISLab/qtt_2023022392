/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6857
 * Dataset record id: teacher::codenet_68686ae739fc1e4d_variant_a::grounded_direct_v1
 * sample_id: codenet_68686ae739fc1e4d_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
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
unsigned int collapse_stride_gcd(int *data, int n, int stride, int relax) {
    if (data == 0 || n <= 0 || stride <= 0) return 0u;
    if (relax < 0) relax = -relax;

    unsigned int g = 0u;
    long long idx = 0;

    while (idx < (long long)n) {
        long long raw = (long long)data[(int)idx];
        if (raw < 0) raw = -raw;
        unsigned int v = (unsigned int)raw;

        if (v != 0u) {
            if (g == 0u) {
                g = v;
            } else {
                unsigned int a = g;
                unsigned int b = v;
                while (b != 0u) {
                    unsigned int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }

        idx += (long long)stride;
    }

    if (g == 0u) return 0u;

    idx = 0;
    while (idx < (long long)n) {
        long long x = (long long)data[(int)idx];
        long long g64 = (long long)g;

        if (x % g64 == 0) {
            x /= g64;
        } else if (x > (long long)relax) {
            x -= (long long)relax;
        } else if (x < -(long long)relax) {
            x += (long long)relax;
        }

        data[(int)idx] = (int)x;
        idx += (long long)stride;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int collapse_stride_gcd(int *data, int n, int stride, int relax)
{
    if (data == 0 || n <= 0 || stride <= 0) return 0u;
    if (relax < 0) relax = -relax;

    unsigned int g = 0u;
    long long count = ((long long)n - 1ll) / (long long)stride + 1ll;

    for (long long i = 0; i < count; ++i) {
        long long raw = (long long)data[(int)(i * (long long)stride)];
        if (raw < 0) raw = -raw;
        unsigned int v = (unsigned int)raw;

        if (v != 0u) {
            if (g == 0u) {
                g = v;
            } else {
                unsigned int a = g;
                unsigned int b = v;
                while (b != 0u) {
                    unsigned int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }
    }

    if (g == 0u) return 0u;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    long long i = 0;
    if (g == 0x80000000u) {
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t vx = __riscv_vlse32_v_i32m1(data + i * (long long)stride, byte_stride, vl);

            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vx, 0, vl);
            vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(vx, (int)0x80000000u, vl);
            vbool32_t mdiv = __riscv_vmor_mm_b32(m0, mmin, vl);

            vint32m1_t vout = vx;
            vout = __riscv_vmerge_vvm_i32m1(vout, __riscv_vsub_vx_i32m1(vx, relax, vl),
                                            __riscv_vmsgt_vx_i32m1_b32(vx, relax, vl), vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, __riscv_vadd_vx_i32m1(vx, relax, vl),
                                            __riscv_vmslt_vx_i32m1_b32(vx, -relax, vl), vl);

            vint32m1_t vdiv = __riscv_vsra_vx_i32m1(vx, 31, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vdiv, mdiv, vl);

            __riscv_vsse32_v_i32m1(data + i * (long long)stride, byte_stride, vout, vl);
            i += (long long)vl;
        }
    } else {
        int g_i32 = (int)g;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t vx = __riscv_vlse32_v_i32m1(data + i * (long long)stride, byte_stride, vl);

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, g_i32, vl);
            vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vx, g_i32, vl);

            vint32m1_t vout = vx;
            vout = __riscv_vmerge_vvm_i32m1(vout, __riscv_vsub_vx_i32m1(vx, relax, vl),
                                            __riscv_vmsgt_vx_i32m1_b32(vx, relax, vl), vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, __riscv_vadd_vx_i32m1(vx, relax, vl),
                                            __riscv_vmslt_vx_i32m1_b32(vx, -relax, vl), vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vdiv, mdiv, vl);

            __riscv_vsse32_v_i32m1(data + i * (long long)stride, byte_stride, vout, vl);
            i += (long long)vl;
        }
    }

    return g;
}
