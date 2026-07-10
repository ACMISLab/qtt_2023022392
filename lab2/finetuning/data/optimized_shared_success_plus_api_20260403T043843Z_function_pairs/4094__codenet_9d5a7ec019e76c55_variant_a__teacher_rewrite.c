/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4094
 * Dataset record id: teacher::codenet_9d5a7ec019e76c55_variant_a::grounded_direct_v1
 * sample_id: codenet_9d5a7ec019e76c55_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int stride_crossing_score(const float *signal, int n, int stride, float level, float *score_out) {
    if (score_out != 0) {
        *score_out = 0.0f;
    }
    if (signal == 0 || score_out == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    int crossings = 0;
    float score = 0.0f;
    float prev = signal[0];

    for (int i = 1; i < n; ++i) {
        float curr = signal[i * stride];
        int crossed = (prev < level && curr >= level) || (prev > level && curr <= level);

        if (crossed) {
            ++crossings;
            float diff = curr - prev;
            if (diff < 0.0f) {
                diff = -diff;
            }
            score += diff;
        } else if (curr > level) {
            score += (curr - level) * 0.5f;
        } else {
            score += (level - curr) * 0.125f;
        }

        prev = curr;
    }

    *score_out = score;
    return crossings;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_crossing_score(const float *signal, int n, int stride, float level, float *score_out)
{
    if (score_out != 0) {
        *score_out = 0.0f;
    }
    if (signal == 0 || score_out == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    long byte_stride = (long)stride * (long)sizeof(float);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vscore_acc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vint32m1_t vcross_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vprev = __riscv_vlse32_v_f32m1(
            signal + (long)(i - 1) * (long)stride, byte_stride, vl);
        vfloat32m1_t vcurr = __riscv_vlse32_v_f32m1(
            signal + (long)i * (long)stride, byte_stride, vl);

        vbool32_t prev_lt = __riscv_vmflt_vf_f32m1_b32(vprev, level, vl);
        vbool32_t prev_gt = __riscv_vmfgt_vf_f32m1_b32(vprev, level, vl);
        vbool32_t curr_ge = __riscv_vmfge_vf_f32m1_b32(vcurr, level, vl);
        vbool32_t curr_le = __riscv_vmfle_vf_f32m1_b32(vcurr, level, vl);

        vbool32_t cross1 = __riscv_vmand_mm_b32(prev_lt, curr_ge, vl);
        vbool32_t cross2 = __riscv_vmand_mm_b32(prev_gt, curr_le, vl);
        vbool32_t crossed = __riscv_vmor_mm_b32(cross1, cross2, vl);

        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vcurr, vprev, vl);
        vfloat32m1_t vabsdiff = __riscv_vfsgnjx_vv_f32m1(vdiff, vdiff, vl);

        vfloat32m1_t vdelta = __riscv_vfadd_vf_f32m1(vcurr, -level, vl);
        vfloat32m1_t vpos = __riscv_vfmul_vf_f32m1(vdelta, 0.5f, vl);
        vfloat32m1_t vneg = __riscv_vfmul_vf_f32m1(vdelta, -0.125f, vl);

        vbool32_t pos_mask = __riscv_vmfgt_vf_f32m1_b32(vcurr, level, vl);
        vfloat32m1_t vnoncross = __riscv_vmerge_vvm_f32m1(vneg, vpos, pos_mask, vl);
        vfloat32m1_t vcontrib = __riscv_vmerge_vvm_f32m1(vnoncross, vabsdiff, crossed, vl);

        vscore_acc = __riscv_vfadd_vv_f32m1(vscore_acc, vcontrib, vl);

        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone_i = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vcnt = __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, crossed, vl);
        vcross_acc = __riscv_vadd_vv_i32m1(vcross_acc, vcnt, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvlmax_e32m1();

    vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred_i = __riscv_vredsum_vs_i32m1_i32m1(vcross_acc, vzero_i, vlmax);
    int32_t crossings;
    __riscv_vse32_v_i32m1(&crossings, vred_i, 1);

    vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred_f = __riscv_vfredosum_vs_f32m1_f32m1(vscore_acc, vzero_f, vlmax);
    float score;
    __riscv_vse32_v_f32m1(&score, vred_f, 1);

    *score_out = score;
    return (int)crossings;
}
