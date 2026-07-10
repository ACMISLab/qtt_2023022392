/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2707
 * Dataset record id: teacher::codenet_63fe198a35c70dd9_variant_a::grounded_direct_v1
 * sample_id: codenet_63fe198a35c70dd9_variant_a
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
int append_strided_filtered_sum(int *list, int capacity, int *len,
                                const int *tail, int tail_size,
                                int stride, int threshold)
{
    int *p;
    int idx = 0;
    int sum = 0;

    if (!list || !len || !tail || capacity < 0 || tail_size < 0 || stride <= 0)
        return -1;
    if (*len < 0 || *len > capacity)
        return -1;

    p = list + *len;
    while (idx < tail_size && (p - list) < capacity) {
        int v = tail[idx];
        if (v > threshold) {
            *p = v;
            sum += v;
            ++p;
        }
        idx += stride;
    }

    *len = (int)(p - list);
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int append_strided_filtered_sum(int *list, int capacity, int *len, const int *tail, int tail_size, int stride,
                                int threshold)
{
    if (!list || !len || !tail || capacity < 0 || tail_size < 0 || stride <= 0) {
        return -1;
    }
    if (*len < 0 || *len > capacity) {
        return -1;
    }

    int out_len = *len;
    if (out_len >= capacity || tail_size <= 0) {
        *len = out_len;
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;

    int idx = 0;
    while (idx < tail_size && out_len < capacity) {
        int remaining = tail_size - idx;
        int positions = (remaining + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)positions);

        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(tail + idx), byte_stride, vl);
        vbool32_t m_keep = __riscv_vmsgt_vx_i32m1_b32(v, threshold, vl);
        size_t kept = __riscv_vcpop_m_b32(m_keep, vl);

        if (kept) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m_keep, vl);
            size_t cap_rem = (size_t)(capacity - out_len);
            size_t store = kept < cap_rem ? kept : cap_rem;

            __riscv_vse32_v_i32m1((int32_t *)(list + out_len), packed, store);

            vbool32_t m_store = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)store, vlmax);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, packed, m_store, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vlmax);

            out_len += (int)store;
            if (out_len >= capacity) {
                break;
            }
        }

        idx += (int)vl * stride;
    }

    *len = out_len;

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero1, vlmax);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, red, 1);
    return (int)sum;
}
