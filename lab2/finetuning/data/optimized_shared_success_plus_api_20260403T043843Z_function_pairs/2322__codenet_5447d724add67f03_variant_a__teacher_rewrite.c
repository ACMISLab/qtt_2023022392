/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2322
 * Dataset record id: teacher::codenet_5447d724add67f03_variant_a::grounded_direct_v1
 * sample_id: codenet_5447d724add67f03_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
float fuse_tail_stride_reduce(const float *data, const int *arrival, int n, int time, int stride, float *state)
{
    if (data == 0 || arrival == 0 || state == 0 || n <= 1 || stride <= 0) {
        return 0.0f;
    }

    int i = 0;
    float total = 0.0f;

    while (i < n - 1) {
        int ptr = i;
        while (ptr < n && arrival[ptr] > time) {
            ptr++;
        }
        if (ptr >= n - 1) {
            break;
        }

        int rpt = ptr + 1;
        float local = 0.0f;

        while (rpt < n) {
            float sample = *(data + rpt * stride);
            float prev = state[rpt];

            if (sample >= prev) {
                state[rpt] = prev + 0.5f * (sample - prev);
            } else {
                state[rpt] = prev - 0.25f * (prev - sample);
            }

            if (arrival[rpt] <= time) {
                local += state[rpt];
            } else {
                local -= 0.1f * state[rpt];
            }

            rpt++;
        }

        state[ptr] = local;
        total += local;
        i = ptr + 1;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float fuse_tail_stride_reduce(const float *data, const int *arrival, int n, int time, int stride, float *state)
{
    if (data == 0 || arrival == 0 || state == 0 || n <= 1 || stride <= 0) {
        return 0.0f;
    }

    float total = 0.0f;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    for (int i = 0; i < n - 1;) {
        int ptr = i;
        while (ptr < n && arrival[ptr] > time) {
            ptr++;
        }
        if (ptr >= n - 1) {
            break;
        }

        int rpt0 = ptr + 1;
        size_t remaining0 = (size_t)(n - rpt0);
        size_t vl = __riscv_vsetvl_e32m1(remaining0);
        vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t v_acc = v_zero;

        int rpt = rpt0;
        for (; rpt + (int)vl <= n; rpt += (int)vl) {
            const float *data_ptr = data + (ptrdiff_t)rpt * (ptrdiff_t)stride;
            vfloat32m1_t v_sample = __riscv_vlse32_v_f32m1(data_ptr, byte_stride, vl);
            vfloat32m1_t v_prev = __riscv_vle32_v_f32m1(state + rpt, vl);

            vfloat32m1_t v_diff = __riscv_vfsub_vv_f32m1(v_sample, v_prev, vl);
            vfloat32m1_t v_base = __riscv_vfmacc_vf_f32m1(v_prev, 0.25f, v_diff, vl);
            vfloat32m1_t v_diff_pos = __riscv_vfmax_vf_f32m1(v_diff, 0.0f, vl);
            vfloat32m1_t v_upd = __riscv_vfmacc_vf_f32m1(v_base, 0.25f, v_diff_pos, vl);
            __riscv_vse32_v_f32m1(state + rpt, v_upd, vl);

            vint32m1_t v_arr = __riscv_vle32_v_i32m1(arrival + rpt, vl);
            vbool32_t m_arr = __riscv_vmsle_vx_i32m1_b32(v_arr, time, vl);
            vfloat32m1_t v_neg = __riscv_vfmul_vf_f32m1(v_upd, -0.1f, vl);
            vfloat32m1_t v_contrib = __riscv_vmerge_vvm_f32m1(v_neg, v_upd, m_arr, vl);
            v_acc = __riscv_vfadd_vv_f32m1(v_acc, v_contrib, vl);
        }

        vfloat32m1_t v_red = __riscv_vfredusum_vs_f32m1_f32m1(v_acc, v_zero, vl);
        float local = __riscv_vfmv_f_s_f32m1_f32(v_red);
        for (; rpt < n; ++rpt) {
            float sample = *(data + (ptrdiff_t)rpt * (ptrdiff_t)stride);
            float prev = state[rpt];
            float updated = (sample >= prev) ? (0.5f * sample + 0.5f * prev)
                                             : (0.25f * sample + 0.75f * prev);
            state[rpt] = updated;
            local += (arrival[rpt] <= time) ? updated : (-0.1f * updated);
        }
        state[ptr] = local;
        total += local;
        i = ptr + 1;
    }

    return total;
}
