/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6774
 * Dataset record id: teacher::codenet_46b49aa9bcb037fb_variant_a::grounded_direct_v1
 * sample_id: codenet_46b49aa9bcb037fb_variant_a
 * split: val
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
int stride_conditional_pack_reduce(const int *src, int n, int stride, int threshold, int *dst, int dst_len, long long *sum_out)
{
    if (src == 0 || dst == 0 || sum_out == 0 || n <= 0 || stride <= 0 || dst_len <= 0) {
        return 0;
    }

    int src_idx = 0;
    int dst_idx = 0;
    long long acc = 0;

    while (src_idx < n && dst_idx < dst_len) {
        int v = *(src + src_idx);
        if (v >= threshold) {
            *(dst + dst_idx) = v;
            acc += (long long)v * (dst_idx + 1);
            dst_idx++;
        } else if (((src_idx / stride) & 1) == 0) {
            int adjusted = threshold - v;
            *(dst + dst_idx) = adjusted;
            acc -= (long long)adjusted;
            dst_idx++;
        }
        src_idx += stride;
    }

    int packed = dst_idx;
    while (dst_idx < dst_len) {
        *(dst + dst_idx) = 0;
        dst_idx++;
    }

    *sum_out = acc;
    return packed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_pack_reduce(const int *src, int n, int stride, int threshold, int *dst, int dst_len, long long *sum_out)
{
    if (src == 0 || dst == 0 || sum_out == 0 || n <= 0 || stride <= 0 || dst_len <= 0) {
        return 0;
    }

    int src_idx = 0;
    int dst_idx = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax32 = __riscv_vsetvl_e32m1((size_t)-1);
    size_t vlmax64 = __riscv_vsetvl_e64m2(vlmax32);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);
    size_t max_used = 0;

    while (src_idx < n && dst_idx < dst_len) {
        int remaining = n - src_idx;
        int remaining_iters = (remaining + stride - 1) / stride;
        int remaining_slots = dst_len - dst_idx;

        size_t avl = (size_t)remaining_iters;
        if ((size_t)remaining_slots < avl)
            avl = (size_t)remaining_slots;
        size_t vl = __riscv_vsetvl_e32m1(avl);

        vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src + src_idx, byte_stride, vl);

        vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vsrc, threshold, vl);

        int iter_base = src_idx / stride;
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1u, vl);
        vbool32_t meven;
        if (iter_base & 1) {
            meven = __riscv_vmseq_vx_u32m1_b32(vpar, 1u, vl);
        } else {
            meven = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);
        }

        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vsrc, threshold, vl);
        vbool32_t madj = __riscv_vmand_mm_b32(meven, mlt, vl);
        vbool32_t msel = __riscv_vmor_mm_b32(mge, madj, vl);

        unsigned long packed = __riscv_vcpop_m_b32(msel, vl);
        if (packed != 0) {
            vint32m1_t vadj = __riscv_vrsub_vx_i32m1(vsrc, threshold, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vadj, vsrc, mge, vl);

            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vtype = __riscv_vmerge_vvm_i32m1(vzero32, vone, mge, vl);

            vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vout, msel, vl);
            vint32m1_t vtype_pack = __riscv_vcompress_vm_i32m1(vtype, msel, vl);

            size_t vl_store = __riscv_vsetvl_e32m1((size_t)packed);
            __riscv_vse32_v_i32m1((int32_t *)(dst + dst_idx), vpack, vl_store);

            vbool32_t mtype = __riscv_vmsne_vx_i32m1_b32(vtype_pack, 0, vl_store);
            vuint32m1_t vid2 = __riscv_vid_v_u32m1(vl_store);
            vint32m1_t vpos = __riscv_vreinterpret_v_u32m1_i32m1(vid2);
            vpos = __riscv_vadd_vx_i32m1(vpos, dst_idx + 1, vl_store);

            vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vpack, vpos, vl_store);
            vint64m2_t vneg = __riscv_vwmul_vx_i64m2(vpack, -1, vl_store);

            vbool32_t mnot = __riscv_vmnot_m_b32(mtype, vl_store);
            vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl_store);
            vint64m2_t vprod_m = __riscv_vmerge_vvm_i64m2(vzero64, vprod, mtype, vl_store);
            vint64m2_t vneg_m = __riscv_vmerge_vvm_i64m2(vzero64, vneg, mnot, vl_store);
            vint64m2_t vcontrib = __riscv_vadd_vv_i64m2(vprod_m, vneg_m, vl_store);
            vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vl_store);
            if (vl_store > max_used)
                max_used = vl_store;

            dst_idx += (int)packed;
        }

        src_idx += (int)vl * stride;
    }

    int packed = dst_idx;
    while (dst_idx < dst_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(dst_len - dst_idx));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + dst_idx), vz, vl);
        dst_idx += (int)vl;
    }

    long long acc = 0;
    if (max_used) {
        size_t vl_red = __riscv_vsetvl_e64m2(max_used);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl_red);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl_red);
        size_t one = __riscv_vsetvl_e64m1(1);
        __riscv_vse64_v_i64m1((int64_t *)&acc, vred, one);
    }

    *sum_out = acc;
    return packed;
}
