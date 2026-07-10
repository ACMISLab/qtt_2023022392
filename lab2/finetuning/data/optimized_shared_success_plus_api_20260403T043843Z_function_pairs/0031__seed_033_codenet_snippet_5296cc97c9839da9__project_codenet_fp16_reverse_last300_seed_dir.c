/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0031
 * Dataset record id: seed_033_codenet_snippet_5296cc97c9839da9
 * sample_id: seed_033_codenet_snippet_5296cc97c9839da9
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
int seed_fn_033_codenet_snip(const _Float16 *restrict ncr, int stride, int aw_len, float *restrict aw_out, float *restrict vr_out) {
    int w_count = 0;
    for (int i = 0; i < aw_len; i++) {
        aw_out[i] = 0.0f;
    }
    for (int i = 2; i < aw_len; ++i) {
        double tw = 0.0;
        for (int s = 2; s <= i; s += 2) {
            float x = (float)ncr[i * stride + s];
            tw += (double)x;
            if (tw > 1.0e13) tw = 1.0e13;
        }
        aw_out[i] = (float)tw;
        if (tw < 1.0e13) w_count++;
    }
    for (int a = 1; a <= 30 && (a + 1) < aw_len; ++a) {
        float left = aw_out[a];
        float right = aw_out[a + 1];
        vr_out[a - 1] = right - left;
    }
    return w_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_033_codenet_snip(const _Float16 *restrict ncr, int stride, int aw_len, float *restrict aw_out, float *restrict vr_out) {
    int w_count = 0;
    for (int i = 0; i < aw_len; i++) {
        aw_out[i] = 0.0f;
    }
    for (int i = 2; i < aw_len; ++i) {
        size_t k = (size_t)(i >> 1);
        const _Float16 *row = ncr + (ptrdiff_t)i * (ptrdiff_t)stride + 2;

        size_t vlmax = __riscv_vsetvl_e64m4(k);
        vfloat64m4_t vsum = __riscv_vfmv_v_f_f64m4(0.0, vlmax);
        for (size_t idx = 0; idx < k;) {
            size_t vl = __riscv_vsetvl_e64m4(k - idx);
            vfloat16m1_t vh = __riscv_vlse16_v_f16m1(row + (ptrdiff_t)(idx * 2), (ptrdiff_t)4, vl);
            vfloat32m2_t vf = __riscv_vfwcvt_f_f_v_f32m2(vh, vl);
            vfloat64m4_t vd = __riscv_vfwcvt_f_f_v_f64m4(vf, vl);
            vsum = __riscv_vfadd_vv_f64m4(vsum, vd, vl);
            idx += vl;
        }
        vfloat64m1_t red = __riscv_vfredosum_vs_f64m4_f64m1(vsum, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
        double tw = __riscv_vfmv_f_s_f64m1_f64(red);
        if (tw > 1.0e13) tw = 1.0e13;
        aw_out[i] = (float)tw;
        if (tw < 1.0e13) w_count++;
    }
    for (int a = 1; a <= 30 && (a + 1) < aw_len; ++a) {
        float left = aw_out[a];
        float right = aw_out[a + 1];
        vr_out[a - 1] = right - left;
    }
    return w_count;
}
