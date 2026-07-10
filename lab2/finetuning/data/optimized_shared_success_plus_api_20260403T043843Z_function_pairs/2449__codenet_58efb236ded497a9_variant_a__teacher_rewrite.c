/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2449
 * Dataset record id: teacher::codenet_58efb236ded497a9_variant_a::grounded_direct_v1
 * sample_id: codenet_58efb236ded497a9_variant_a
 * split: train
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
float bidirectional_strided_reduce(const float *arr, int n, int begin, int end, int stride, float gate) {
    if (arr == 0 || n <= 0 || stride <= 0) return 0.0f;
    if (begin < 0) begin = 0;
    if (end > n) end = n;
    if (begin >= end) return 0.0f;

    const float *base = arr + begin;
    int width = end - begin;
    float left_acc = 0.0f, right_acc = 0.0f;
    float left_state = 0.0f, right_state = 0.0f;

    for (int l = 0, r = width - 1; l <= r; l += stride, r -= stride) {
        float lv = base[l];
        if (lv - left_state > gate) {
            left_state += 0.6f * (lv - left_state);
        } else {
            left_state *= 0.9f;
        }
        left_acc += left_state;

        if (l == r) break;

        float rv = base[r];
        if (right_state - rv > gate) {
            right_state += 0.6f * (rv - right_state);
        } else {
            right_state *= 0.9f;
        }
        right_acc += right_state;
    }

    return left_acc + right_acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float bidirectional_strided_reduce(const float *arr, int n, int begin, int end, int stride, float gate)
{
    if (arr == 0 || n <= 0 || stride <= 0) return 0.0f;
    if (begin < 0) begin = 0;
    if (end > n) end = n;
    if (begin >= end) return 0.0f;

    const float *base = arr + begin;
    int width = end - begin;

    const size_t vl = __riscv_vsetvl_e32m1(2);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vbool32_t m_left = __riscv_vmseq_vx_u32m1_b32(vid, 0, vl);
    const vbool32_t m_right = __riscv_vmseq_vx_u32m1_b32(vid, 1, vl);
    const vbool32_t m_both = __riscv_vmor_mm_b32(m_left, m_right, vl);

    vfloat32m1_t vstate = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

    const float neg_gate = -gate;
    const float alpha = 0.6f;
    const float decay = 0.9f;

    for (int l = 0, r = width - 1; l <= r; l += stride, r -= stride) {
        const float lv = base[l];
        const float rv = base[r];

        vfloat32m1_t vval = __riscv_vfmv_v_f_f32m1(lv, vl);
        vval = __riscv_vmerge_vvm_f32m1(vval, __riscv_vfmv_v_f_f32m1(rv, vl), m_right, vl);

        const vfloat32m1_t diff = __riscv_vfsub_vv_f32m1(vval, vstate, vl);

        const vbool32_t cond_l = __riscv_vmfgt_vf_f32m1_b32(diff, gate, vl);
        const vbool32_t cond_r = __riscv_vmflt_vf_f32m1_b32(diff, neg_gate, vl);
        const vbool32_t mcond =
            __riscv_vmor_mm_b32(__riscv_vmand_mm_b32(cond_l, m_left, vl),
                                __riscv_vmand_mm_b32(cond_r, m_right, vl), vl);

        const vfloat32m1_t state_if =
            __riscv_vfadd_vv_f32m1(vstate, __riscv_vfmul_vf_f32m1(diff, alpha, vl), vl);
        const vfloat32m1_t state_else = __riscv_vfmul_vf_f32m1(vstate, decay, vl);
        const vfloat32m1_t new_state = __riscv_vmerge_vvm_f32m1(state_else, state_if, mcond, vl);

        const vbool32_t m_active = (l == r) ? m_left : m_both;
        vstate = __riscv_vmerge_vvm_f32m1(vstate, new_state, m_active, vl);
        vacc = __riscv_vfadd_vv_f32m1_m(m_active, vacc, vstate, vl);
    }

    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl));
}
