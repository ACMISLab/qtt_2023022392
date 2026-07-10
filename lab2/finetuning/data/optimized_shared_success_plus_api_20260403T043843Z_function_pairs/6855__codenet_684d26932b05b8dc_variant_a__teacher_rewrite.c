/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6855
 * Dataset record id: teacher::codenet_684d26932b05b8dc_variant_a::grounded_direct_v1
 * sample_id: codenet_684d26932b05b8dc_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int gcd_reduce_stride(const int *arr, int n, int stride){
    int i = 0;
    int g = 0;
    if (stride <= 0) {
        stride = 1;
    }
    while (i < n) {
        int v = arr[i * stride];
        if (v < 0) {
            v = -v;
        }
        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int x = g;
                int y = v;
                while (y > 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                g = x;
            }
        }
        i++;
    }
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_reduce_stride(const int *arr, int n, int stride)
{
    int i = 0;
    unsigned int g_tail = 0u;
    if (stride <= 0) {
        stride = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vg = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vone = __riscv_vmv_v_x_u32m1(1u, vlmax);

    while (i + (int)vlmax <= n) {
        vint32m1_t vv = __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vlmax);
        vint32m1_t vs = __riscv_vsra_vx_i32m1(vv, 31, vlmax);
        vint32m1_t va = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, vs, vlmax), vs, vlmax);
        vuint32m1_t vb = __riscv_vreinterpret_v_i32m1_u32m1(va);

        vuint32m1_t a = vg;
        vuint32m1_t b = vb;
        while (1) {
            vbool32_t vm = __riscv_vmsne_vx_u32m1_b32(b, 0u, vlmax);
            if (__riscv_vcpop_m_b32(vm, vlmax) == 0) {
                break;
            }
            vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(vone, b, vm, vlmax);
            vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b_safe, vlmax);
            a = __riscv_vmerge_vvm_u32m1(a, b, vm, vlmax);
            b = __riscv_vmerge_vvm_u32m1(b, r, vm, vlmax);
        }
        vg = a;
        i += (int)vlmax;
    }

    while (i < n) {
        int v = arr[(ptrdiff_t)i * (ptrdiff_t)stride];
        unsigned int x = (v < 0) ? (unsigned int)(-(long long)v) : (unsigned int)v;
        if (x != 0u) {
            if (g_tail == 0u) {
                g_tail = x;
            } else {
                unsigned int a = g_tail;
                unsigned int b = x;
                while (b != 0u) {
                    unsigned int r = a % b;
                    a = b;
                    b = r;
                }
                g_tail = a;
            }
        }
        ++i;
    }

    size_t vlr = vlmax;
    vuint32m1_t vred = vg;
    while (vlr > 1) {
        size_t half = vlr / 2;
        size_t vl2 = vlr - half;
        vuint32m1_t vshift = __riscv_vslidedown_vx_u32m1(vred, half, vlr);

        vuint32m1_t a = vred;
        vuint32m1_t b = vshift;
        while (1) {
            vbool32_t vm = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl2);
            if (__riscv_vcpop_m_b32(vm, vl2) == 0) {
                break;
            }
            vuint32m1_t b_safe = __riscv_vmerge_vvm_u32m1(__riscv_vmv_v_x_u32m1(1u, vl2), b, vm, vl2);
            vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b_safe, vl2);
            a = __riscv_vmerge_vvm_u32m1(a, b, vm, vl2);
            b = __riscv_vmerge_vvm_u32m1(b, r, vm, vl2);
        }
        vred = a;
        vlr = vl2;
    }

    uint32_t tmp[1];
    __riscv_vse32_v_u32m1(tmp, vred, 1);
    unsigned int g = tmp[0];
    if (g_tail != 0u) {
        if (g == 0u) {
            g = g_tail;
        } else {
            unsigned int a = g;
            unsigned int b = g_tail;
            while (b != 0u) {
                unsigned int r = a % b;
                a = b;
                b = r;
            }
            g = a;
        }
    }

    return (int)g;
}
