/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0042
 * Dataset record id: seed_051_codenet_snippet_3f3ba74ea2f25f9f
 * sample_id: seed_051_codenet_snippet_3f3ba74ea2f25f9f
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
void seed_fn_051_codenet_snip(int TSum, const _Float16 *restrict in, float *restrict vMax) {
    if (TSum < 0) {
        return;
    }
    vMax[0] = 0.0f;
    for (int t = 1; t < TSum; t++) {
        float slack = (float)in[t];
        if (slack < 0.0f) {
            slack = -slack;
        }
        vMax[t] = 1000000.0f + slack;
    }
    vMax[TSum] = 0.0f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_051_codenet_snip(int TSum, const _Float16 *restrict in, float *restrict vMax) {
    if (TSum < 0) {
        return;
    }
    vMax[0] = 0.0f;

    int t = 1;
    for (; t < TSum;) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(TSum - t));
        vfloat16m1_t vin = __riscv_vle16_v_f16m1(in + t, vl);
        vfloat32m2_t vslack = __riscv_vfwcvt_f_f_v_f32m2(vin, vl);
        vslack = __riscv_vfabs_v_f32m2(vslack, vl);
        vfloat32m2_t vout = __riscv_vfadd_vf_f32m2(vslack, 1000000.0f, vl);
        __riscv_vse32_v_f32m2(vMax + t, vout, vl);
        t += (int)vl;
    }

    vMax[TSum] = 0.0f;
}
