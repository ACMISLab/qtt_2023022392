/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1984
 * Dataset record id: teacher::codenet_47b604fb121b6a65_variant_a::grounded_direct_v1
 * sample_id: codenet_47b604fb121b6a65_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int reorder_by_threshold_stride(int *arr, int n, int stride, int threshold, int *work) {
    if (arr == 0 || work == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i;
    int write = 0;
    long selected_sum = 0;

    for (i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v >= threshold) {
            work[write++] = v;
            selected_sum += v;
        }
    }

    for (i = 0; i < n; i += stride) {
        int v = arr[i];
        if (v < threshold) {
            if (((i / stride) & 1) != 0) {
                v += (int)(selected_sum % 11L);
            } else if (v < 0 && (selected_sum & 1L)) {
                v = -v;
            }
            work[write++] = v;
        }
    }

    int slot = 0;
    for (i = 0; i < n; i += stride) {
        arr[i] = work[slot++];
    }

    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reorder_by_threshold_stride(int *arr, int n, int stride, int threshold, int *work)
{
    if (arr == 0 || work == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int write = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int *base = arr + (ptrdiff_t)idx * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t msel = __riscv_vmsge_vx_i32m1_b32(v, threshold, vl);

        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vsum = __riscv_vadd_vv_i64m2_m(msel, vsum, v64, vl);

        size_t k = __riscv_vcpop_m_b32(msel, vl);
        if (k) {
            vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(v, msel, vl);
            __riscv_vse32_v_i32m1((int32_t *)(work + write), vpacked, k);
            write += (int)k;
        }

        idx += (int)vl;
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero1, vlmax);
    long selected_sum = (long)__riscv_vmv_x_s_i64m1_i64(vred);

    int sum_mod_11 = (int)(selected_sum % 11L);
    int sum_is_odd = (int)(selected_sum & 1L);

    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int *base = arr + (ptrdiff_t)idx * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v, threshold, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx, vl);
        vuint32m1_t vparity = __riscv_vand_vx_u32m1(vindex, 1u, vl);
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vparity, 0u, vl);
        vbool32_t madd = __riscv_vmand_mm_b32(mlt, modd, vl);

        vint32m1_t vout = v;
        vout = __riscv_vadd_vx_i32m1_m(madd, vout, sum_mod_11, vl);

        if (sum_is_odd) {
            vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vparity, 0u, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
            vbool32_t mneg_even = __riscv_vmand_mm_b32(mlt, meven, vl);
            mneg_even = __riscv_vmand_mm_b32(mneg_even, mneg, vl);

            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero32, vout, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, vneg, mneg_even, vl);
        }

        size_t k = __riscv_vcpop_m_b32(mlt, vl);
        if (k) {
            vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vout, mlt, vl);
            __riscv_vse32_v_i32m1((int32_t *)(work + write), vpacked, k);
            write += (int)k;
        }

        idx += (int)vl;
    }

    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(work + idx), vl);
        __riscv_vsse32_v_i32m1((int32_t *)(arr + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, vw, vl);
        idx += (int)vl;
    }

    return write;
}
