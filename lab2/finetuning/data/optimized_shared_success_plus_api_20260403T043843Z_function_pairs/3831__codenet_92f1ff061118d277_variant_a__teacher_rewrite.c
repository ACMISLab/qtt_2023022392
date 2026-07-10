/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3831
 * Dataset record id: teacher::codenet_92f1ff061118d277_variant_a::grounded_direct_v1
 * sample_id: codenet_92f1ff061118d277_variant_a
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
long long reverse_trimmed_stride_reduce(const int *input, int n, int stride, int *output, int output_len) {
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || output_len <= 0) {
        return 0;
    }

    int end = n - 1;
    while (end >= 0 && input[end * stride] == 0) {
        end--;
    }

    long long reduction = 0;
    int src_idx = end;
    int dst_idx = 0;

    while (src_idx >= 0 && dst_idx < output_len) {
        int value = input[src_idx * stride];
        int mapped = value;

        if (mapped < 0) {
            mapped = -mapped;
        }
        if ((dst_idx & 1) == 1 && mapped > 0) {
            mapped -= 1;
        }

        output[dst_idx] = mapped;
        reduction += mapped;

        if (dst_idx > 0 && output[dst_idx] < output[dst_idx - 1]) {
            reduction += (long long)(output[dst_idx - 1] - output[dst_idx]);
        }

        src_idx--;
        dst_idx++;
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reverse_trimmed_stride_reduce(const int *input, int n, int stride, int *output, int output_len) {
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || output_len <= 0) {
        return 0;
    }

    int end = n - 1;
    while (end >= 0 && input[(ptrdiff_t)end * (ptrdiff_t)stride] == 0) {
        end--;
    }
    if (end < 0) {
        return 0;
    }

    int limit = end + 1;
    if (limit > output_len) {
        limit = output_len;
    }
    if (limit <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = -(ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vdiffsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int src_idx = end;
    int dst_idx = 0;
    int prev_scalar = 0;

    while (dst_idx < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - dst_idx));
        const int32_t *base = (const int32_t *)(input + (ptrdiff_t)src_idx * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        const vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t mapped = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(v, sign, vl), sign, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vdst = __riscv_vadd_vx_u32m1(vid, (uint32_t)dst_idx, vl);
        vbool32_t odd =
            __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(vdst, 1u, vl), 1u, vl);
        vbool32_t gt0 = __riscv_vmsgt_vx_i32m1_b32(mapped, 0, vl);
        vbool32_t adjust = __riscv_vmand_mm_b32(odd, gt0, vl);
        mapped = __riscv_vadd_vx_i32m1_m(adjust, mapped, -1, vl);

        __riscv_vse32_v_i32m1((int32_t *)(output + dst_idx), mapped, vl);

        int insert = prev_scalar;
        if (dst_idx == 0) {
            insert = __riscv_vmv_x_s_i32m1_i32(mapped);
        }
        const vint32m1_t prev_vec = __riscv_vslide1up_vx_i32m1(mapped, insert, vl);
        const vint32m1_t diff = __riscv_vsub_vv_i32m1(prev_vec, mapped, vl);
        const vint32m1_t posdiff = __riscv_vmax_vx_i32m1(diff, 0, vl);

        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(mapped, 0, vl), vl);
        vdiffsum = __riscv_vadd_vv_i64m2(vdiffsum, __riscv_vwadd_vx_i64m2(posdiff, 0, vl), vl);

        prev_scalar = output[dst_idx + (int)vl - 1];
        src_idx -= (int)vl;
        dst_idx += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    const long long sum_mapped =
        __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax));
    const long long sum_diff =
        __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vdiffsum, vzero64, vlmax));
    return sum_mapped + sum_diff;
}
