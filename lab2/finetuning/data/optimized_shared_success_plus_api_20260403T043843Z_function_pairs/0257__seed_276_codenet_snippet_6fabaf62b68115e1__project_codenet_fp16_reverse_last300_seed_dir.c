/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0257
 * Dataset record id: seed_276_codenet_snippet_6fabaf62b68115e1
 * sample_id: seed_276_codenet_snippet_6fabaf62b68115e1
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
double seed_fn_276_codenet_snip(
    int current,
    int mask,
    int size,
    const int *restrict dvds,
    const float *restrict svs,
    const float *restrict score,
    const _Float16 *restrict bonus)
{
    int row = dvds[current] * size;
    double best = -(double)score[row + current];
    for (int i = 0; i < size; ++i) {
        if ((mask & (1 << i)) == 0) {
            int idx = row + dvds[i];
            double cand = (double)svs[i] - (double)score[idx] + 0.5 * (double)((float)bonus[i]);
            if (cand > best) {
                best = cand;
            }
        }
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_276_codenet_snip(
    int current,
    int mask,
    int size,
    const int *restrict dvds,
    const float *restrict svs,
    const float *restrict score,
    const _Float16 *restrict bonus)
{
    int row = dvds[current] * size;
    double best = -(double)score[row + current];
    if (size <= 0) {
        return best;
    }

    if (!(best == best)) {
        return best;
    }

    const double neg_inf = -__builtin_huge_val();
    size_t vlmax = __riscv_vsetvl_e16m1((size_t)size);
    vfloat64m4_t best_v = __riscv_vfmv_v_f_f64m4(neg_inf, vlmax);

    for (int i = 0; i < size; i += (int)vlmax) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(size - i));

        vfloat16m1_t b16 = __riscv_vle16_v_f16m1(bonus + i, vl);
        vfloat32m2_t b32 = __riscv_vfwcvt_f_f_v_f32m2(b16, vl);
        vfloat64m4_t b64 = __riscv_vfwcvt_f_f_v_f64m4(b32, vl);
        vfloat64m4_t b64_half = __riscv_vfmul_vf_f64m4(b64, 0.5, vl);

        vfloat32m2_t sv32 = __riscv_vle32_v_f32m2(svs + i, vl);
        vfloat64m4_t sv64 = __riscv_vfwcvt_f_f_v_f64m4(sv32, vl);

        vint32m2_t dvd32 = __riscv_vle32_v_i32m2(dvds + i, vl);
        vint32m2_t idx32 = __riscv_vadd_vx_i32m2(dvd32, row, vl);
        vuint32m2_t uidx32 = __riscv_vreinterpret_v_i32m2_u32m2(idx32);
        vuint32m2_t offs = __riscv_vsll_vx_u32m2(uidx32, 2, vl);
        vfloat32m2_t sc32 = __riscv_vluxei32_v_f32m2(score, offs, vl);
        vfloat64m4_t sc64 = __riscv_vfwcvt_f_f_v_f64m4(sc32, vl);

        vfloat64m4_t cand = __riscv_vfsub_vv_f64m4(sv64, sc64, vl);
        cand = __riscv_vfadd_vv_f64m4(cand, b64_half, vl);

        vuint32m2_t vid = __riscv_vid_v_u32m2(vl);
        vuint32m2_t ii = __riscv_vadd_vx_u32m2(vid, (uint32_t)i, vl);
        vuint32m2_t mvec = __riscv_vmv_v_x_u32m2((uint32_t)mask, vl);
        vuint32m2_t sh = __riscv_vsrl_vv_u32m2(mvec, ii, vl);
        vuint32m2_t bit = __riscv_vand_vx_u32m2(sh, 1, vl);
        vbool16_t active = __riscv_vmseq_vx_u32m2_b16(bit, 0, vl);

        vfloat64m4_t neginf_v = __riscv_vfmv_v_f_f64m4(neg_inf, vl);
        vfloat64m4_t cand_m = __riscv_vmerge_vvm_f64m4(neginf_v, cand, active, vl);
        vbool16_t gt = __riscv_vmfgt_vv_f64m4_b16(cand_m, best_v, vl);
        best_v = __riscv_vmerge_vvm_f64m4(best_v, cand_m, gt, vl);
    }

    vfloat64m1_t red0 = __riscv_vfmv_v_f_f64m1(neg_inf, 1);
    vfloat64m1_t red = __riscv_vfredmax_vs_f64m4_f64m1(best_v, red0, vlmax);
    double vec_best = __riscv_vfmv_f_s_f64m1_f64(red);
    if (vec_best > best) {
        best = vec_best;
    }
    return best;
}
