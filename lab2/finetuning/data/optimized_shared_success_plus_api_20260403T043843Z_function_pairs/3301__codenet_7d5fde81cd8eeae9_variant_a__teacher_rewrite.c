/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3301
 * Dataset record id: teacher::codenet_7d5fde81cd8eeae9_variant_a::grounded_direct_v1
 * sample_id: codenet_7d5fde81cd8eeae9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int reduce_stride_diff_gcd(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    int base = arr[0];
    int g = 0;
    int i = 1;
    const int *p = arr + stride;

    while (i < n) {
        int diff = *p - base;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff != 0) {
            if (g == 0) {
                g = diff;
            } else {
                int a = g;
                int b = diff;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }

        p += stride;
        i++;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_diff_gcd(const int *arr, int n, int stride)
{
    if (arr == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    int base = arr[0];
    int g = 0;
    int count = n - 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int32_t *src = (const int32_t *)(arr + stride);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    size_t chunk = 1;
    while ((chunk << 1) <= vlmax) {
        chunk <<= 1;
    }

    int i = 0;
    while (i + (int)chunk <= count) {
        vint32m1_t vs = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, chunk);
        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vs, base, chunk);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, chunk);
        vdiff =
            __riscv_vmerge_vvm_i32m1(vdiff, __riscv_vneg_v_i32m1(vdiff, chunk), mneg, chunk);

        vint32m1_t v = vdiff;
        size_t len = chunk;
        while (len > 1) {
            size_t half = len >> 1;
            vint32m1_t vhi = __riscv_vslidedown_vx_i32m1(v, half, len);
            vint32m1_t a = v;
            vint32m1_t b = vhi;

            while (1) {
                vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, half);
                if (__riscv_vcpop_m_b32(mb, half) == 0) {
                    break;
                }
                vint32m1_t r = __riscv_vrem_vv_i32m1(a, b, half);
                a = __riscv_vmerge_vvm_i32m1(a, b, mb, half);
                b = __riscv_vmerge_vvm_i32m1(b, r, mb, half);
            }

            v = a;
            len = half;
        }

        int g_chunk = __riscv_vmv_x_s_i32m1_i32(v);
        if (g_chunk != 0) {
            if (g == 0) {
                g = g_chunk;
            } else {
                int a = g;
                int b = g_chunk;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }

        i += (int)chunk;
    }

    const int *p = arr + (i + 1) * stride;
    while (i < count) {
        int diff = *p - base;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff != 0) {
            if (g == 0) {
                g = diff;
            } else {
                int a = g;
                int b = diff;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }

        p += stride;
        i++;
    }

    return g;
}
