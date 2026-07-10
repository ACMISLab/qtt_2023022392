/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7104
 * Dataset record id: teacher::codenet_d0c5a5ae2bacf762_variant_a::grounded_direct_v1
 * sample_id: codenet_d0c5a5ae2bacf762_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void propagate_segment_scores(float *buffer, int node_count, int node_span, int step, float damp, float cap) {
    if (buffer == 0 || node_count <= 1 || node_span <= 0 || step <= 0) {
        return;
    }

    for (int i = node_count - 1; i > 0; --i) {
        float *parent = buffer + i * node_span;
        float *left = buffer + (2 * i) * node_span;
        float *right = buffer + (2 * i + 1) * node_span;
        float sum = 0.0f;
        int count = 0;

        for (int k = 0; k < node_span; k += step) {
            float merged = 0.5f * (left[k] + right[k]) - damp * parent[k];

            if (merged > cap) {
                merged = cap + 0.25f * (merged - cap);
            } else if (merged < -cap) {
                merged = -cap + 0.25f * (merged + cap);
            }

            parent[k] = merged;
            sum += merged;
            ++count;
        }

        if (count > 0) {
            parent[node_span - 1] = sum / (float)count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void propagate_segment_scores(float *buffer, int node_count, int node_span, int step, float damp, float cap)
{
    if (buffer == 0 || node_count <= 1 || node_span <= 0 || step <= 0) {
        return;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(float);
    const int sample_count = 1 + (node_span - 1) / step;
    const float neg_damp = -damp;
    const float neg_cap = -cap;
    const float cap_scale = 0.75f * cap;

    for (int i = node_count - 1; i > 0; --i) {
        float *parent = buffer + i * node_span;
        float *left = buffer + (2 * i) * node_span;
        float *right = buffer + (2 * i + 1) * node_span;
        int idx = 0;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)sample_count);
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        while (idx < sample_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(sample_count - idx));
            float *pbase = parent + idx * step;
            float *lbase = left + idx * step;
            float *rbase = right + idx * step;

            vfloat32m1_t vleft = __riscv_vlse32_v_f32m1(lbase, byte_stride, vl);
            vfloat32m1_t vright = __riscv_vlse32_v_f32m1(rbase, byte_stride, vl);
            vfloat32m1_t vparent = __riscv_vlse32_v_f32m1(pbase, byte_stride, vl);

            vfloat32m1_t vmerged = __riscv_vfadd_vv_f32m1(vleft, vright, vl);
            vmerged = __riscv_vfmul_vf_f32m1(vmerged, 0.5f, vl);
            vfloat32m1_t vdamped = __riscv_vfmul_vf_f32m1(vparent, neg_damp, vl);
            vmerged = __riscv_vfadd_vv_f32m1(vmerged, vdamped, vl);

            vbool32_t mask_gt = __riscv_vmfgt_vf_f32m1_b32(vmerged, cap, vl);
            vbool32_t mask_lt = __riscv_vmflt_vf_f32m1_b32(vmerged, neg_cap, vl);

            vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vmerged, 0.25f, vl);
            vfloat32m1_t vhi = __riscv_vfadd_vf_f32m1(vscaled, cap_scale, vl);
            vfloat32m1_t vlo = __riscv_vfsub_vf_f32m1(vscaled, cap_scale, vl);

            vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vmerged, vhi, mask_gt, vl);
            vout = __riscv_vmerge_vvm_f32m1(vout, vlo, mask_lt, vl);

            __riscv_vsse32_v_f32m1(pbase, byte_stride, vout, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, vout, vl);

            idx += (int)vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
        float sum = __riscv_vfmv_f_s_f32m1_f32(vred);
        parent[node_span - 1] = sum / (float)sample_count;
    }
}
