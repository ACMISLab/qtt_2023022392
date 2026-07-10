/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1787
 * Dataset record id: teacher::codenet_4022b490b7bf3831_variant_a::grounded_direct_v1
 * sample_id: codenet_4022b490b7bf3831_variant_a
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
int reduce_clamped_argmin_stride(const float *x, int n, int stride, float clamp,
                                 float *min_value, int *min_index, float *sq_sum)
{
    if (min_value) {
        *min_value = 0.0f;
    }
    if (min_index) {
        *min_index = -1;
    }
    if (sq_sum) {
        *sq_sum = 0.0f;
    }

    if (x == 0 || n <= 0 || stride <= 0 || clamp < 0.0f) {
        return 0;
    }

    float local_min = 0.0f;
    int local_idx = -1;
    float local_sum = 0.0f;
    int active_count = 0;

    for (int i = 0; i < n; ++i) {
        float v = x[i * stride];

        if (v > clamp) {
            v = clamp + 0.25f * (v - clamp);
        } else if (v < -clamp) {
            v = -clamp + 0.25f * (v + clamp);
        }

        local_sum += v * v;

        if (local_idx < 0 || v < local_min) {
            local_min = v;
            local_idx = i;
        }

        if (v != 0.0f) {
            ++active_count;
        }
    }

    if (min_value) {
        *min_value = local_min;
    }
    if (min_index) {
        *min_index = local_idx;
    }
    if (sq_sum) {
        *sq_sum = local_sum;
    }

    return active_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_clamped_argmin_stride(const float *x, int n, int stride, float clamp, float *min_value, int *min_index, float *sq_sum)
{
    if (min_value) {
        *min_value = 0.0f;
    }
    if (min_index) {
        *min_index = -1;
    }
    if (sq_sum) {
        *sq_sum = 0.0f;
    }

    if (x == 0 || n <= 0 || stride <= 0 || clamp < 0.0f) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    const float quarter = 0.25f;
    const float three_quarters = 0.75f;
    const float pos_base = three_quarters * clamp;
    const float neg_base = -three_quarters * clamp;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vone_u = __riscv_vmv_v_x_u32m1(1u, vlmax);

    vfloat32m1_t vsq_acc = vzero_f;
    vuint32m1_t vcount_acc = vzero_u;

    const float pos_inf = __builtin_inff();
    vfloat32m1_t vmin_acc = __riscv_vfmv_v_f_f32m1(pos_inf, vlmax);
    vuint32m1_t vidx_acc = vzero_u;

    vuint32m1_t vseq = __riscv_vid_v_u32m1(vlmax);

    float first_v = x[0];
    if (first_v > clamp) {
        first_v = clamp + quarter * (first_v - clamp);
    } else if (first_v < -clamp) {
        first_v = -clamp + quarter * (first_v + clamp);
    }
    const int first_is_nan = __builtin_isnan(first_v) ? 1 : 0;

    for (int i = 0; i < n; i += (int)vlmax) {
        int rem = n - i;
        vbool32_t m_active =
            __riscv_vmsltu_vx_u32m1_b32(vseq, (uint32_t)rem, vlmax);

        const float *base = (stride == 1) ? (x + i) : (x + (ptrdiff_t)i * (ptrdiff_t)stride);
        vfloat32m1_t vx = (stride == 1)
                              ? __riscv_vle32_v_f32m1_m(m_active, base, vlmax)
                              : __riscv_vlse32_v_f32m1_m(m_active, base, byte_stride, vlmax);
        vx = __riscv_vmerge_vvm_f32m1(vzero_f, vx, m_active, vlmax);

        vbool32_t m_gt = __riscv_vmfgt_vf_f32m1_b32(vx, clamp, vlmax);
        vbool32_t m_lt = __riscv_vmflt_vf_f32m1_b32(vx, -clamp, vlmax);

        vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vx, quarter, vlmax);
        vfloat32m1_t vpos = __riscv_vfadd_vf_f32m1(vscaled, pos_base, vlmax);
        vfloat32m1_t vneg = __riscv_vfadd_vf_f32m1(vscaled, neg_base, vlmax);

        vfloat32m1_t vadj = __riscv_vmerge_vvm_f32m1(vx, vpos, m_gt, vlmax);
        vadj = __riscv_vmerge_vvm_f32m1(vadj, vneg, m_lt, vlmax);

        vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vadj, vadj, vlmax);
        vsq_acc = __riscv_vfadd_vv_f32m1(vsq_acc, vsq, vlmax);

        vbool32_t m_nz = __riscv_vmfne_vf_f32m1_b32(vadj, 0.0f, vlmax);
        vuint32m1_t vinc = __riscv_vmerge_vvm_u32m1(vzero_u, vone_u, m_nz, vlmax);
        vcount_acc = __riscv_vadd_vv_u32m1(vcount_acc, vinc, vlmax);

        if (!first_is_nan) {
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vseq, (uint32_t)i, vlmax);
            vbool32_t m_lt_min = __riscv_vmflt_vv_f32m1_b32(vadj, vmin_acc, vlmax);
            vbool32_t m_upd = __riscv_vmand_mm_b32(m_active, m_lt_min, vlmax);
            vmin_acc = __riscv_vmerge_vvm_f32m1(vmin_acc, vadj, m_upd, vlmax);
            vidx_acc = __riscv_vmerge_vvm_u32m1(vidx_acc, vidx, m_upd, vlmax);
        }
    }

    float local_sum;
    {
        vfloat32m1_t vsum_init = vzero_f;
        vfloat32m1_t vsum_red = __riscv_vfredosum_vs_f32m1_f32m1(vsq_acc, vsum_init, vlmax);
        local_sum = __riscv_vfmv_f_s_f32m1_f32(vsum_red);
    }

    int active_count;
    {
        vuint32m1_t vcnt_init = vzero_u;
        vuint32m1_t vcnt_red = __riscv_vredsum_vs_u32m1_u32m1(vcount_acc, vcnt_init, vlmax);
        active_count = (int)__riscv_vmv_x_s_u32m1_u32(vcnt_red);
    }

    float local_min = first_v;
    int local_idx = 0;
    if (!first_is_nan) {
        vfloat32m1_t vmin_init = __riscv_vfmv_v_f_f32m1(pos_inf, vlmax);
        vfloat32m1_t vmin_red = __riscv_vfredmin_vs_f32m1_f32m1(vmin_acc, vmin_init, vlmax);
        local_min = __riscv_vfmv_f_s_f32m1_f32(vmin_red);

        vbool32_t m_eq = __riscv_vmfeq_vf_f32m1_b32(vmin_acc, local_min, vlmax);
        vuint32m1_t vmax_u = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vlmax);
        vuint32m1_t vidx_sel = __riscv_vmerge_vvm_u32m1(vmax_u, vidx_acc, m_eq, vlmax);
        vuint32m1_t vidx_red = __riscv_vredminu_vs_u32m1_u32m1(vidx_sel, vmax_u, vlmax);
        local_idx = (int)__riscv_vmv_x_s_u32m1_u32(vidx_red);
    }

    if (min_value) {
        *min_value = local_min;
    }
    if (min_index) {
        *min_index = local_idx;
    }
    if (sq_sum) {
        *sq_sum = local_sum;
    }

    return active_count;
}
