/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3622
 * Dataset record id: teacher::codenet_8ae3cf74ec558f62_variant_a::grounded_direct_v1
 * sample_id: codenet_8ae3cf74ec558f62_variant_a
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
int reduce_clamped_gaps(const int *values, const int *right_bound, int count, int stride, int slack, int *mark) {
    if (values == 0 || right_bound == 0 || mark == 0 || count <= 0 || stride <= 0) {
        return 0;
    }
    if (slack < 0) {
        slack = 0;
    }

    int left_bound = 0;
    int total = 0;

    for (int i = 0; i < count; ++i) {
        int idx = i * stride;
        int v = *(values + idx);

        if (v > left_bound) {
            left_bound = v;
        }

        int rb = *(right_bound + idx);
        int cap = (left_bound < rb) ? left_bound : rb;
        int gap = cap - v;

        if (gap > slack) {
            int inc = gap - slack;
            total += inc;
            *(mark + idx) = inc;
        } else if (gap > 0) {
            total += gap;
            *(mark + idx) = 0;
        } else {
            *(mark + idx) = -1;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_clamped_gaps(const int *values, const int *right_bound, int count, int stride, int slack, int *mark)
{
    if (values == 0 || right_bound == 0 || mark == 0 || count <= 0 || stride <= 0) {
        return 0;
    }
    if (slack < 0) {
        slack = 0;
    }

    int left_bound = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t v_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const int *v_base = values + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *rb_base = right_bound + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t v_vals = __riscv_vlse32_v_i32m1((const int32_t *)v_base, byte_stride, vl);
        vint32m1_t v_rbs = __riscv_vlse32_v_i32m1((const int32_t *)rb_base, byte_stride, vl);

        vint32m1_t v_prefix = v_vals;
        vint32m1_t v_lb = __riscv_vmv_v_x_i32m1(left_bound, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t v_shift = __riscv_vslideup_vx_i32m1(v_lb, v_prefix, off, vl);
            v_prefix = __riscv_vmax_vv_i32m1(v_prefix, v_shift, vl);
        }

        vint32m1_t v_cap = __riscv_vmin_vv_i32m1(v_prefix, v_rbs, vl);
        vint32m1_t v_gap = __riscv_vsub_vv_i32m1(v_cap, v_vals, vl);

        vbool32_t m_gap_gt0 = __riscv_vmsgt_vx_i32m1_b32(v_gap, 0, vl);
        vbool32_t m_gap_gt_slack = __riscv_vmsgt_vx_i32m1_b32(v_gap, slack, vl);

        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_slack = __riscv_vmv_v_x_i32m1(slack, vl);
        vint32m1_t v_inc = __riscv_vsub_vv_i32m1(v_gap, v_slack, vl);

        vint32m1_t v_contrib = v_zero;
        v_contrib = __riscv_vmerge_vvm_i32m1(v_contrib, v_gap, m_gap_gt0, vl);
        v_contrib = __riscv_vmerge_vvm_i32m1(v_contrib, v_inc, m_gap_gt_slack, vl);

        vint32m1_t v_marks = __riscv_vmv_v_x_i32m1(-1, vl);
        v_marks = __riscv_vmerge_vvm_i32m1(v_marks, v_zero, m_gap_gt0, vl);
        v_marks = __riscv_vmerge_vvm_i32m1(v_marks, v_inc, m_gap_gt_slack, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(mark + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, v_marks, vl);
        v_acc = __riscv_vadd_vv_i32m1(v_acc, v_contrib, vl);

        vint32m1_t v_last = __riscv_vslidedown_vx_i32m1(v_prefix, vl - 1, vl);
        left_bound = __riscv_vmv_x_s_i32m1_i32(v_last);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t v_sum0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(v_acc, v_sum0, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(v_sum);
}
