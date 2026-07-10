/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2600
 * Dataset record id: teacher::codenet_5ea583d698f0dc64_variant_a::grounded_direct_v1
 * sample_id: codenet_5ea583d698f0dc64_variant_a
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
int min_strided_weighted(const float *x, const float *w, int n, int stride, float clip, float *min_val, int *min_offset, float *accum)
{
    if (!x || !w || !min_val || !min_offset || !accum || n <= 0 || stride <= 0) {
        return -1;
    }

    float best = x[0] * w[0];
    int best_off = 0;
    float sum = 0.0f;

    for (int i = 0; i < n; ++i) {
        int off = i * stride;
        float score = x[off] * w[i];

        if (score < clip) {
            sum += score;
        } else {
            sum += clip;
        }

        if (score < best) {
            best = score;
            best_off = off;
        } else if ((i & 1) && score > clip) {
            sum -= 0.25f * w[i];
        }
    }

    *min_val = best;
    *min_offset = best_off;
    *accum = sum;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_strided_weighted(const float *x, const float *w, int n, int stride, float clip, float *min_val, int *min_offset, float *accum)
{
    if (!x || !w || !min_val || !min_offset || !accum || n <= 0 || stride <= 0) {
        return -1;
    }

    float best = x[0] * w[0];
    int best_off = 0;
    ptrdiff_t x_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    float sum_scalar = 0.0f;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vx = __riscv_vlse32_v_f32m1(x + (ptrdiff_t)i * stride, x_byte_stride, vl);
        vfloat32m1_t vw = __riscv_vle32_v_f32m1(w + i, vl);
        vfloat32m1_t vscore = __riscv_vfmul_vv_f32m1(vx, vw, vl);

        vbool32_t m_newmin = __riscv_vmflt_vf_f32m1_b32(vscore, best, vl);
        long first_new = __riscv_vfirst_m_b32(m_newmin, vl);
        size_t proc = (first_new < 0) ? vl : (size_t)first_new;

        if (proc > 0) {
            vuint32m1_t vseq = __riscv_vid_v_u32m1(vl);
            vbool32_t m_prefix = __riscv_vmsltu_vx_u32m1_b32(vseq, (uint32_t)proc, vl);

            vbool32_t m_lt_clip = __riscv_vmflt_vf_f32m1_b32(vscore, clip, vl);
            vfloat32m1_t vclip = __riscv_vfmv_v_f_f32m1(clip, vl);
            vfloat32m1_t vbase = __riscv_vmerge_vvm_f32m1(vclip, vscore, m_lt_clip, vl);

            vuint32m1_t vodd = __riscv_vand_vx_u32m1(vseq, 1u, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vodd, 0u, vl);
            if (i & 1) m_odd = __riscv_vmnot_m_b32(m_odd, vl);

            vbool32_t m_gt_clip = __riscv_vmfgt_vf_f32m1_b32(vscore, clip, vl);
            vbool32_t m_sub = __riscv_vmand_mm_b32(m_odd, m_gt_clip, vl);
            m_sub = __riscv_vmand_mm_b32(m_sub, m_prefix, vl);

            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t vbase_m = __riscv_vmerge_vvm_f32m1(vzero, vbase, m_prefix, vl);

            vfloat32m1_t vsub = __riscv_vfmul_vf_f32m1(vw, 0.25f, vl);
            vfloat32m1_t vsub_m = __riscv_vmerge_vvm_f32m1(vzero, vsub, m_sub, vl);

            vsum = __riscv_vfadd_vv_f32m1(vsum, vbase_m, vl);
            vsum = __riscv_vfsub_vv_f32m1(vsum, vsub_m, vl);
        }

        if (first_new < 0) {
            i += (int)vl;
        } else {
            int idx = i + (int)first_new;
            int off = idx * stride;
            float score = x[off] * w[idx];

            if (score < clip) sum_scalar += score;
            else sum_scalar += clip;

            best = score;
            best_off = off;
            i = idx + 1;
        }
    }

    size_t vlred = __riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t v_red = __riscv_vfredosum_vs_f32m1_f32m1(vsum, __riscv_vfmv_v_f_f32m1(0.0f, vlred), vlred);
    float sum = sum_scalar + __riscv_vfmv_f_s_f32m1_f32(v_red);

    *min_val = best;
    *min_offset = best_off;
    *accum = sum;
    return 0;
}
