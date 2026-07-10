/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0052
 * Dataset record id: seed_061_codenet_snippet_ad18917ec61feb5e
 * sample_id: seed_061_codenet_snippet_ad18917ec61feb5e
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
float seed_fn_061_codenet_snip(float *restrict ma, const _Float16 *restrict in, int tmax2) {
    for (int i = 0; i <= tmax2; ++i) {
        float x = (float)in[i];
        ma[i] = 0.5f * (float)i + x;
    }
    for (int i = tmax2; i >= 0; --i) {
        float t = 0.5f * (float)i;
        float lim = 0.5f * (float)tmax2 - t;
        if (ma[i] > lim) {
            ma[i] = lim;
        }
    }
    float s = 0.0f;
    for (int i = 0; i <= tmax2; ++i) {
        s += ma[i];
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_061_codenet_snip(float *restrict ma, const _Float16 *restrict in, int tmax2) {
    int n = tmax2 + 1;
    float half_tmax2 = 0.5f * (float)tmax2;

    size_t vlmax = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t vsum = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t vin = __riscv_vle16_v_f16m1(in + i, vl);
        vfloat32m2_t x = __riscv_vfwcvt_f_f_v_f32m2(vin, vl);

        vuint32m2_t vid = __riscv_vid_v_u32m2(vl);
        vuint32m2_t idx_u = __riscv_vadd_vx_u32m2(vid, (uint32_t)i, vl);
        vint32m2_t idx_i = __riscv_vreinterpret_v_u32m2_i32m2(idx_u);
        vfloat32m2_t idx_f = __riscv_vfcvt_f_x_v_f32m2(idx_i, vl);
        vfloat32m2_t half_i = __riscv_vfmul_vf_f32m2(idx_f, 0.5f, vl);

        vfloat32m2_t val = __riscv_vfadd_vv_f32m2(half_i, x, vl);
        vfloat32m2_t vhalf_tmax2 = __riscv_vfmv_v_f_f32m2(half_tmax2, vl);
        vfloat32m2_t lim = __riscv_vfsub_vv_f32m2(vhalf_tmax2, half_i, vl);
        vbool16_t m_gt = __riscv_vmfgt_vv_f32m2_b16(val, lim, vl);
        vfloat32m2_t out = __riscv_vmerge_vvm_f32m2(val, lim, m_gt, vl);

        __riscv_vse32_v_f32m2(ma + i, out, vl);
        vsum = __riscv_vfadd_vv_f32m2(vsum, out, vl);

        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m2_f32m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(red);
}
