/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0536
 * Dataset record id: teacher::codenet_11753d59a47266bb_variant_a::grounded_direct_v1
 * sample_id: codenet_11753d59a47266bb_variant_a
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
int reverse_stride_select_sum(const int *src, int n, int stride, int threshold, int *dst, int dst_len)
{
    int last = 0;
    int i;
    int out = 0;
    int sum = 0;

    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || dst_len <= 0) {
        return 0;
    }

    while (last + stride < n) {
        last += stride;
    }

    i = last;
    while (i >= 0 && out < dst_len) {
        int v = src[i];
        if (v >= threshold) {
            dst[out] = v;
            sum += v;
            out++;
        }
        i -= stride;
    }

    while (out < dst_len) {
        dst[out] = 0;
        out++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_stride_select_sum(const int *src, int n, int stride, int threshold, int *dst, int dst_len)
{
    int last = 0;
    int out = 0;
    int sum = 0;

    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || dst_len <= 0) {
        return 0;
    }

    while (last + stride < n) {
        last += stride;
    }

    int i = last;
    ptrdiff_t byte_stride = -((ptrdiff_t)stride * (ptrdiff_t)sizeof(int));

    while (i >= 0 && out < dst_len) {
        int remaining = i / stride + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(src + i, byte_stride, vl);
        vbool32_t msel = __riscv_vmsge_vx_i32m1_b32(vs, threshold, vl);

        size_t selected = __riscv_vcpop_m_b32(msel, vl);
        if (selected != 0) {
            size_t space = (size_t)(dst_len - out);
            size_t store_vl = selected < space ? selected : space;

            vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vs, msel, vl);
            __riscv_vse32_v_i32m1(dst + out, vpack, store_vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, store_vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vpack, vzero, store_vl);
            sum += __riscv_vmv_x_s_i32m1_i32(vred);

            out += (int)store_vl;
            if (store_vl != selected) {
                break;
            }
        }

        i -= (int)vl * stride;
    }

    while (out < dst_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(dst_len - out));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst + out, vzero, vl);
        out += (int)vl;
    }

    return sum;
}
