/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6608
 * Dataset record id: teacher::codenet_00cee110a61bc0d5_variant_a::grounded_direct_v1
 * sample_id: codenet_00cee110a61bc0d5_variant_a
 * split: val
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
int gcd_stride_reduce(const int *arr, int count, int stride) {
    if (arr == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int g = 0;
    while (i < count) {
        int v = arr[i * stride];
        if (v < 0) {
            v = -v;
        }

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }

        i++;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd_stride_reduce(const int *arr, int count, int stride)
{
    if (arr == 0 || count <= 0 || stride <= 0) return 0;

    int i = 0;
    int g = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (i < count && g == 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vx = __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)i * stride, byte_stride, vl);
        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vx, 0, vl);
        long first = __riscv_vfirst_m_b32(mnz, vl);
        if (first < 0) {
            i += (int)vl;
            continue;
        }

        vint32m1_t slid = __riscv_vslidedown_vx_i32m1(vx, (size_t)first, vl);
        int32_t v = 0;
        __riscv_vse32_v_i32m1(&v, slid, 1);
        int vv = (int)v;
        if (vv < 0) vv = -vv;
        g = vv;
        i += (int)first + 1;
    }

    while (i < count) {
        int v = arr[i * stride];
        if (v < 0) v = -v;
        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                while (b != 0) {
                    int r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
        }
        i++;
    }

    return g;
}
