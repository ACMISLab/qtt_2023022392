/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0569
 * Dataset record id: teacher::codenet_29a9131f5ca9f5d0_variant_a::grounded_direct_v1
 * sample_id: codenet_29a9131f5ca9f5d0_variant_a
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
int strided_masked_min_reduce(const float *src, const unsigned char *mask, int n, int stride, float baseline, float *min_out, int *idx_out, float *sum_out)
{
    if (src == 0 || mask == 0 || min_out == 0 || idx_out == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    float best = 0.0f;
    int best_idx = -1;
    float sum = 0.0f;

    for (int i = 0; i < n; ++i) {
        int pos = i * stride;
        float v = src[pos];

        if (mask[i] != 0) {
            float shifted = v - baseline;
            sum += shifted;
            if (best_idx < 0 || shifted < best) {
                best = shifted;
                best_idx = i;
            }
        } else if (v > baseline) {
            sum += (v - baseline) * 0.5f;
        }
    }

    *min_out = best;
    *idx_out = best_idx;
    *sum_out = sum;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_masked_min_reduce(const float *src, const unsigned char *mask, int n, int stride, float baseline, float *min_out, int *idx_out, float *sum_out)
{
    if (src == 0 || mask == 0 || min_out == 0 || idx_out == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    float sum = 0.0f;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)n);
    vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

    vfloat32m4_t vbest = __riscv_vfmv_v_f_f32m4(__builtin_inff(), vlmax);
    vuint32m4_t vbest_idx = __riscv_vmv_v_x_u32m4(~0u, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        const float *base = src + (ptrdiff_t)i * (ptrdiff_t)stride;

        vfloat32m4_t v = __riscv_vlse32_v_f32m4(base, byte_stride, vl);
        vfloat32m4_t v_shifted = __riscv_vfsub_vf_f32m4(v, baseline, vl);
        vfloat32m4_t v_half = __riscv_vfmul_vf_f32m4(v_shifted, 0.5f, vl);

        vuint8m1_t vm = __riscv_vle8_v_u8m1(mask + i, vl);
        vbool8_t m_masked = __riscv_vmsne_vx_u8m1_b8(vm, 0, vl);
        vbool8_t m_unmasked = __riscv_vmseq_vx_u8m1_b8(vm, 0, vl);
        vbool8_t m_pos = __riscv_vmfgt_vf_f32m4_b8(v_shifted, 0.0f, vl);
        vbool8_t m_unmasked_pos = __riscv_vmand_mm_b8(m_unmasked, m_pos, vl);

        vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t vcontrib = __riscv_vmerge_vvm_f32m4(vzero, v_half, m_unmasked_pos, vl);
        vcontrib = __riscv_vmerge_vvm_f32m4(vcontrib, v_shifted, m_masked, vl);
        vsum = __riscv_vfadd_vv_f32m4(vsum, vcontrib, vl);

        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vuint32m4_t vind = __riscv_vadd_vx_u32m4(vid, (unsigned)i, vl);
        vbool8_t m_lt = __riscv_vmflt_vv_f32m4_b8(v_shifted, vbest, vl);
        vbool8_t m_update = __riscv_vmand_mm_b8(m_masked, m_lt, vl);
        vbest = __riscv_vmerge_vvm_f32m4(vbest, v_shifted, m_update, vl);
        vbest_idx = __riscv_vmerge_vvm_u32m4(vbest_idx, vind, m_update, vl);

        i += (int)vl;
    }

    float sum_lanes[vlmax];
    __riscv_vse32_v_f32m4(sum_lanes, vsum, vlmax);
    for (size_t lane = 0; lane < vlmax; ++lane) {
        sum += sum_lanes[lane];
    }

    float best_vals[vlmax];
    uint32_t best_idx_lanes[vlmax];
    __riscv_vse32_v_f32m4(best_vals, vbest, vlmax);
    __riscv_vse32_v_u32m4(best_idx_lanes, vbest_idx, vlmax);

    float best = 0.0f;
    uint32_t best_idx_u = ~0u;
    for (size_t lane = 0; lane < vlmax; ++lane) {
        uint32_t idx = best_idx_lanes[lane];
        if (idx == ~0u) {
            continue;
        }

        float v = best_vals[lane];
        if (best_idx_u == ~0u || v < best || (v == best && idx < best_idx_u)) {
            best = v;
            best_idx_u = idx;
        }
    }

    int best_idx = (best_idx_u == ~0u) ? -1 : (int)best_idx_u;

    *min_out = best;
    *idx_out = best_idx;
    *sum_out = sum;
    return 0;
}
