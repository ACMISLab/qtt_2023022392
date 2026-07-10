/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4616
 * Dataset record id: teacher::codenet_b290a856a41b4bbb_variant_a::grounded_direct_v1
 * sample_id: codenet_b290a856a41b4bbb_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long prune_stride_reduce(int *values, int *weights, int length, int pivot, int keep_left, int stride, int threshold) {
    if (values == 0 || weights == 0 || length <= 1) {
        return 0;
    }
    if (pivot < 0 || pivot >= length) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int remove_pos = keep_left ? (pivot + 1) : pivot;
    if (remove_pos >= length) {
        remove_pos = length - 1;
    }

    int removed_value = values[remove_pos];

    for (int i = remove_pos; i < length - 1; ++i) {
        values[i] = values[i + 1];
        weights[i] = weights[i + 1];
    }

    int new_length = length - 1;
    long long acc = 0;

    for (int i = 0; i < new_length; i += stride) {
        int mirror = new_length - 1 - i;
        int v = *(values + i);
        int w = *(weights + mirror);

        if (v > threshold) {
            v -= threshold;
            *(weights + mirror) = w + 1;
        } else if ((i & 1) == 0) {
            v += w;
        } else {
            v -= w / 2;
        }

        *(values + i) = v;
        acc += (long long)v * (long long)(i + 1);
    }

    return acc + removed_value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long prune_stride_reduce(int *values, int *weights, int length, int pivot, int keep_left, int stride, int threshold)
{
    if (values == 0 || weights == 0 || length <= 1) {
        return 0;
    }
    if (pivot < 0 || pivot >= length) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int remove_pos = keep_left ? (pivot + 1) : pivot;
    if (remove_pos >= length) {
        remove_pos = length - 1;
    }

    int removed_value = values[remove_pos];

    for (int i = remove_pos; i < length - 1; ++i) {
        values[i] = values[i + 1];
        weights[i] = weights[i + 1];
    }

    int new_length = length - 1;
    long long acc = 0;
    if (new_length <= 0) {
        return (long long)removed_value;
    }

    int step_count = (new_length + stride - 1) / stride;
    if (step_count <= 0) {
        return (long long)removed_value;
    }

    {
        const uintptr_t v_begin = (uintptr_t)values;
        const uintptr_t w_begin = (uintptr_t)weights;
        const uintptr_t bytes = (uintptr_t)new_length * (uintptr_t)sizeof(int);
        if ((v_begin < (w_begin + bytes)) && (w_begin < (v_begin + bytes))) {
            for (int i = 0; i < new_length; i += stride) {
                int mirror = new_length - 1 - i;
                int v = values[i];
                int w = weights[mirror];

                if (v > threshold) {
                    v -= threshold;
                    weights[mirror] = w + 1;
                } else if ((i & 1) == 0) {
                    v += w;
                } else {
                    v -= w / 2;
                }

                values[i] = v;
                acc += (long long)v * (long long)(i + 1);
            }
            return acc + (long long)removed_value;
        }
    }

    const ptrdiff_t vstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const ptrdiff_t wstride = -vstride;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)step_count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int step = 0; step < step_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(step_count - step));

        int base_idx = step * stride;
        int mirror0 = new_length - 1 - base_idx;

        vint32m1_t vv = __riscv_vlse32_v_i32m1(values + base_idx, vstride, vl);
        vint32m1_t wv = __riscv_vlse32_v_i32m1(weights + mirror0, wstride, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, threshold, vl);
        vbool32_t m_notgt = __riscv_vmnot_m_b32(m_gt, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vid, (uint32_t)step, vl);
        vuint32m1_t vidx_u = __riscv_vmul_vx_u32m1(vstep, (uint32_t)stride, vl);
        vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vidx_u, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vlsb, 0u, vl);
        vbool32_t m_add = __riscv_vmand_mm_b32(m_notgt, m_even, vl);

        vint32m1_t v_sub = __riscv_vsub_vx_i32m1(vv, threshold, vl);
        vint32m1_t v_add = __riscv_vadd_vv_i32m1(vv, wv, vl);
        vint32m1_t v_half = __riscv_vdiv_vx_i32m1(wv, 2, vl);
        vint32m1_t v_subhalf = __riscv_vsub_vv_i32m1(vv, v_half, vl);

        vint32m1_t v_new = __riscv_vmerge_vvm_i32m1(v_subhalf, v_add, m_add, vl);
        v_new = __riscv_vmerge_vvm_i32m1(v_new, v_sub, m_gt, vl);

        vint32m1_t w1 = __riscv_vadd_vx_i32m1(wv, 1, vl);
        __riscv_vsse32_v_i32m1(values + base_idx, vstride, v_new, vl);
        __riscv_vsse32_v_i32m1_m(m_gt, weights + mirror0, wstride, w1, vl);

        vuint32m1_t vfac_u = __riscv_vadd_vx_u32m1(vidx_u, (uint32_t)1, vl);
        vint32m1_t vfac = __riscv_vreinterpret_v_u32m1_i32m1(vfac_u);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v_new, 0, vl);
        vint64m2_t f64 = __riscv_vwadd_vx_i64m2(vfac, 0, vl);
        vint64m2_t prod = __riscv_vmul_vv_i64m2(v64, f64, vl);
        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, prod, vl);

        step += (int)vl;
    }

    (void)__riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    acc = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    return acc + (long long)removed_value;
}
