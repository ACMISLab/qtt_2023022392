/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6719
 * Dataset record id: teacher::codenet_343a479c35b05b36_variant_a::grounded_direct_v1
 * sample_id: codenet_343a479c35b05b36_variant_a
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
int settle_strided_usage(int *usage, int length, int elem_pos, int bytes, int stride, int clamp_limit)
{
    if (usage == 0 || length <= 0 || elem_pos < 0 || stride <= 0) {
        return 0;
    }

    int counter = 0;
    int idx = 0;
    while (counter != elem_pos && idx < length) {
        idx += stride;
        counter++;
    }

    if (idx >= length) {
        return 0;
    }

    usage[idx] += bytes;

    int total = 0;
    int i = 0;
    while (i < length) {
        int v = usage[i];
        if (v > clamp_limit) {
            usage[i] = clamp_limit;
            total += clamp_limit;
        } else if (v > 0) {
            total += v;
        }
        i += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int settle_strided_usage(int *usage, int length, int elem_pos, int bytes, int stride, int clamp_limit)
{
    if (usage == 0 || length <= 0 || elem_pos < 0 || stride <= 0) {
        return 0;
    }

    int counter = 0;
    int idx = 0;
    while (counter != elem_pos && idx < length) {
        idx += stride;
        counter++;
    }

    if (idx >= length) {
        return 0;
    }

    usage[idx] += bytes;

    long long tmp_count = (long long)length + (long long)stride - 1;
    int count = (int)(tmp_count / (long long)stride);
    if (count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vtot = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int32_t *base_in = (const int32_t *)(usage + (long long)k * (long long)stride);
        int32_t *base_out = (int32_t *)(usage + (long long)k * (long long)stride);

        vint32m1_t vs = __riscv_vlse32_v_i32m1(base_in, byte_stride, vl);
        vbool32_t gt_high = __riscv_vmsgt_vx_i32m1_b32(vs, (int32_t)clamp_limit, vl);
        vint32m1_t clamped = __riscv_vmerge_vxm_i32m1(vs, (int32_t)clamp_limit, gt_high, vl);
        __riscv_vsse32_v_i32m1(base_out, byte_stride, clamped, vl);

        vint32m1_t vpos = __riscv_vmax_vx_i32m1(vs, 0, vl);
        vint32m1_t vadd = __riscv_vmin_vx_i32m1(vpos, (int32_t)clamp_limit, vl);
        vtot = __riscv_vadd_vv_i32m1(vtot, vadd, vl);

        k += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vtot, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int total = (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    return total;
}
