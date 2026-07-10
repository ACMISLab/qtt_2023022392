/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3442
 * Dataset record id: teacher::codenet_82ae54fcdefd691a_variant_a::grounded_direct_v1
 * sample_id: codenet_82ae54fcdefd691a_variant_a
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
float revise_bucket_after_lookup(
    const int *node_ids,
    const int *next_index,
    float *bucket,
    int count,
    int head,
    int target_id,
    int ct,
    int stride,
    float lift,
    float shrink)
{
    int ptr = head;
    int visited = 0;

    while (ptr >= 0 && ptr < count && node_ids[ptr] != target_id && visited < count) {
        ptr = next_index[ptr];
        visited++;
    }

    if (ptr < 0 || ptr >= count || visited >= count) {
        return 0.0f;
    }

    if (stride <= 0) {
        stride = 1;
    }

    float sum = 0.0f;
    if (ct != 0) {
        int i = ptr % stride;
        while (i < count) {
            float *cell = bucket + i;
            int dist = i - ptr;
            if (dist < 0) {
                dist = -dist;
            }

            if (dist <= ct) {
                *cell += lift;
            } else if (*cell > 0.0f) {
                *cell *= shrink;
            } else {
                *cell -= 0.5f * lift;
            }

            sum += *cell;
            i += stride;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float revise_bucket_after_lookup(const int *node_ids, const int *next_index, float *bucket, int count, int head, int target_id, int ct, int stride, float lift, float shrink)
{
    int ptr = head;
    int visited = 0;

    while (ptr >= 0 && ptr < count && node_ids[ptr] != target_id && visited < count) {
        ptr = next_index[ptr];
        visited++;
    }

    if (ptr < 0 || ptr >= count || visited >= count) {
        return 0.0f;
    }

    if (stride <= 0) {
        stride = 1;
    }

    float sum = 0.0f;
    if (ct != 0) {
        int start = ptr % stride;
        if (start < count) {
            int total = (count - 1 - start) / stride + 1;
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
            float half_lift = 0.5f * lift;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
            vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            for (int lane_base = 0; lane_base < total; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - lane_base));
                float *base = bucket + start + lane_base * stride;

                vfloat32m1_t v_cells = __riscv_vlse32_v_f32m1(base, byte_stride, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t v_lane = __riscv_vadd_vx_u32m1(vid, (unsigned)lane_base, vl);
                vuint32m1_t v_off = __riscv_vmul_vx_u32m1(v_lane, (unsigned)stride, vl);
                vuint32m1_t v_i_u = __riscv_vadd_vx_u32m1(v_off, (unsigned)start, vl);
                vint32m1_t v_i = __riscv_vreinterpret_v_u32m1_i32m1(v_i_u);
                vint32m1_t v_diff = __riscv_vsub_vx_i32m1(v_i, ptr, vl);
                vint32m1_t v_neg = __riscv_vrsub_vx_i32m1(v_diff, 0, vl);
                vint32m1_t v_abs = __riscv_vmax_vv_i32m1(v_diff, v_neg, vl);

                vbool32_t m_in = __riscv_vmsle_vx_i32m1_b32(v_abs, ct, vl);
                vbool32_t m_pos = __riscv_vmfgt_vf_f32m1_b32(v_cells, 0.0f, vl);

                vfloat32m1_t v_lifted = __riscv_vfadd_vf_f32m1(v_cells, lift, vl);
                vfloat32m1_t v_shrunk = __riscv_vfmul_vf_f32m1(v_cells, shrink, vl);
                vfloat32m1_t v_sub = __riscv_vfsub_vf_f32m1(v_cells, half_lift, vl);

                vfloat32m1_t v_else = __riscv_vmerge_vvm_f32m1(v_sub, v_shrunk, m_pos, vl);
                vfloat32m1_t v_out = __riscv_vmerge_vvm_f32m1(v_else, v_lifted, m_in, vl);

                __riscv_vsse32_v_f32m1(base, byte_stride, v_out, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, v_out, vl);

                lane_base += (int)vl;
            }

            __riscv_vsetvl_e32m1(vlmax);
            vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t v_red = __riscv_vfredusum_vs_f32m1_f32m1(vsum, v_zero, vlmax);
            sum = __riscv_vfmv_f_s_f32m1_f32(v_red);
        }
    }

    return sum;
}
