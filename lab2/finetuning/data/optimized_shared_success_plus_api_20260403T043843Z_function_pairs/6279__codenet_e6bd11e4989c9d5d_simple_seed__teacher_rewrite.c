/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6279
 * Dataset record id: teacher::codenet_e6bd11e4989c9d5d_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e6bd11e4989c9d5d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void apply_signed_frac_fp(int n, const float *in_frac, float *out, int t) {
    float sign = 1.0f - 2.0f * (float)(t < 0);
    float inv10 = 0.1f;
    for (int i = 0; i < n; ++i) {
        float base = in_frac[2 * i];
        float digit = in_frac[2 * i + 1];
        out[i] = base * sign + digit * inv10;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_signed_frac_fp(int n, const float *in_frac, float *out, int t)
{
    float sign = (t < 0) ? -1.0f : 1.0f;
    float inv10 = 0.1f;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const float *p = in_frac + (ptrdiff_t)(2 * i);
        ptrdiff_t stride = (ptrdiff_t)(2 * (int)sizeof(float));
        vfloat32m1_t vbase = __riscv_vlse32_v_f32m1(p, stride, vl);
        vfloat32m1_t vdig = __riscv_vlse32_v_f32m1(p + 1, stride, vl);

        vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vbase, sign, vl);
        vout = __riscv_vfmacc_vf_f32m1(vout, inv10, vdig, vl);

        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }
}
