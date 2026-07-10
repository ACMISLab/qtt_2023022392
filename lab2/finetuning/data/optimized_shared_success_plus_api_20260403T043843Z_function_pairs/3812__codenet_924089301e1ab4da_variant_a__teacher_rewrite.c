/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3812
 * Dataset record id: teacher::codenet_924089301e1ab4da_variant_a::grounded_direct_v1
 * sample_id: codenet_924089301e1ab4da_variant_a
 * split: train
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
long long fold_strided_signal(const int *input, int length, int stride, int lsb_to_fill, long long threshold, long long *accum)
{
    if (!input || !accum || length <= 0 || stride <= 0 || lsb_to_fill < 0) {
        return 0;
    }

    unsigned int seed = (unsigned int)length ^ ((unsigned int)stride * 2654435761u);
    int bits_per_iteration = 0;
    while (seed != 0u) {
        bits_per_iteration += (int)(seed & 1u);
        seed >>= 1;
    }
    if (bits_per_iteration == 0) {
        bits_per_iteration = 1;
    }

    long long total = 0;
    for (int i = 0; i < length; i += stride) {
        unsigned long long mixed = 0ULL;

        for (int bit = 0; bit <= lsb_to_fill; bit += bits_per_iteration) {
            int idx = i + bit * stride;
            while (idx >= length) {
                idx -= length;
            }
            mixed ^= ((unsigned long long)(unsigned int)input[idx]) << (bit & 31);
        }

        mixed &= 0x7fffffffffffffffULL;

        long long delta = (long long)(mixed & 0xFFFFULL);
        if ((input[i] & 1) != 0) {
            delta = -delta;
        }

        if ((long long)mixed > threshold) {
            accum[i] += delta;
        } else {
            accum[i] -= (delta >> 1);
        }

        total += accum[i];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

long long fold_strided_signal(const int *input, int length, int stride, int lsb_to_fill,
                             long long threshold, long long *accum)
{
    if (!input || !accum || length <= 0 || stride <= 0 || lsb_to_fill < 0) {
        return 0;
    }

    unsigned int seed = (unsigned int)length ^ ((unsigned int)stride * 2654435761u);
    int bits_per_iteration = 0;
    while (seed != 0u) {
        bits_per_iteration += (int)(seed & 1u);
        seed >>= 1;
    }
    if (bits_per_iteration == 0) {
        bits_per_iteration = 1;
    }

    const int outer_count = (length + stride - 1) / stride;
    const ptrdiff_t acc_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(long long);
    const ptrdiff_t in_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)outer_count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int p = 0; p < outer_count;) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(outer_count - p));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
        vuint32m1_t vi = __riscv_vadd_vx_u32m1(voff, (uint32_t)(p * stride), vl);

        vuint64m2_t vmixed = __riscv_vmv_v_x_u64m2(0, vl);

        for (int bit = 0; bit <= lsb_to_fill; bit += bits_per_iteration) {
            uint32_t offset =
                (uint32_t)(((uint64_t)(unsigned int)bit * (uint64_t)(unsigned int)stride) %
                           (uint64_t)(unsigned int)length);

            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vi, offset, vl);
            vuint32m1_t vidx_minus = __riscv_vsub_vx_u32m1(vidx, (uint32_t)length, vl);
            vbool32_t in_range = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)length, vl);
            vidx = __riscv_vmerge_vvm_u32m1(vidx_minus, vidx, in_range, vl);

            vuint32m1_t vidx_bytes = __riscv_vsll_vx_u32m1(vidx, 2, vl);
            vuint32m1_t vin32 =
                __riscv_vluxei32_v_u32m1((const uint32_t *)input, vidx_bytes, vl);

            vuint64m2_t vin64 = __riscv_vzext_vf2_u64m2(vin32, vl);
            vin64 = __riscv_vsll_vx_u64m2(vin64, (unsigned int)(bit & 31), vl);
            vmixed = __riscv_vxor_vv_u64m2(vmixed, vin64, vl);
        }

        vmixed = __riscv_vand_vx_u64m2(vmixed, 0x7fffffffffffffffULL, vl);
        vint64m2_t vmixed_i = __riscv_vreinterpret_v_u64m2_i64m2(vmixed);

        vint64m2_t vdelta = __riscv_vand_vx_i64m2(vmixed_i, 0xFFFF, vl);

        vint32m1_t vin_i = __riscv_vlse32_v_i32m1((const int32_t *)(input + p * stride),
                                                  in_byte_stride, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vin_i, 1, vl);
        vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);

        vint64m2_t vneg_delta = __riscv_vsub_vv_i64m2(__riscv_vmv_v_x_i64m2(0, vl), vdelta, vl);
        vdelta = __riscv_vmerge_vvm_i64m2(vdelta, vneg_delta, odd, vl);

        vint64m2_t vadj;
        if (threshold < 0) {
            vadj = vdelta;
        } else {
            vbool32_t take_delta =
                __riscv_vmsgtu_vx_u64m2_b32(vmixed, (uint64_t)threshold, vl);
            vint64m2_t vdelta_shift = __riscv_vsra_vx_i64m2(vdelta, 1, vl);
            vint64m2_t vadj_else =
                __riscv_vsub_vv_i64m2(__riscv_vmv_v_x_i64m2(0, vl), vdelta_shift, vl);
            vadj = __riscv_vmerge_vvm_i64m2(vadj_else, vdelta, take_delta, vl);
        }

        vint64m2_t vacc = __riscv_vlse64_v_i64m2((const int64_t *)(accum + p * stride),
                                                 acc_byte_stride, vl);
        vint64m2_t vupdated = __riscv_vadd_vv_i64m2(vacc, vadj, vl);
        __riscv_vsse64_v_i64m2((int64_t *)(accum + p * stride), acc_byte_stride, vupdated, vl);

        vsum = __riscv_vadd_vv_i64m2(vsum, vupdated, vl);
        p += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vreduced = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    int64_t sum_buf[1];
    __riscv_vse64_v_i64m1(sum_buf, vreduced, vl1);

    return (long long)sum_buf[0];
}
