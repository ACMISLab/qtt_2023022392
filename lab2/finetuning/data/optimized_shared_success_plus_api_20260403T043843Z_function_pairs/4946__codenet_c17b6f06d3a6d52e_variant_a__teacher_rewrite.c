/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4946
 * Dataset record id: teacher::codenet_c17b6f06d3a6d52e_variant_a::grounded_direct_v1
 * sample_id: codenet_c17b6f06d3a6d52e_variant_a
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
float stride_conditional_reduce(const float *input, float *output, int n, int stride, float scale, float clamp)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    float sum = 0.0f;
    float prev = 0.0f;

    for (int i = 1; i <= n; ++i) {
        int idx = (i - 1) * stride;
        float v = input[idx] * (scale + 0.02f * (float)i) + 0.15f * prev;

        if (v > clamp) {
            v = clamp - 0.3f * (v - clamp);
        } else if (v < -clamp) {
            v = -clamp + 0.3f * (-clamp - v);
        }

        output[idx] = v;
        sum += v;
        prev = v;
    }

    return sum / (float)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float stride_conditional_reduce(const float *input, float *output, int n, int stride, float scale, float clamp)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    float sum = 0.0f;
    float prev = 0.0f;
    const float neg_clamp = -clamp;
    int pos = 0;
    const ptrdiff_t byte_stride =
        (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    while (pos < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - pos));

        ptrdiff_t idx = (ptrdiff_t)pos * (ptrdiff_t)stride;
        for (size_t j = 0; j < vl; ++j) {
            int i = pos + (int)j + 1;
            float v = input[idx] * (scale + 0.02f * (float)i) + 0.15f * prev;

            if (v > clamp) {
                v = clamp - 0.3f * (v - clamp);
            } else if (v < neg_clamp) {
                v = neg_clamp + 0.3f * (neg_clamp - v);
            }

            output[idx] = v;
            prev = v;
            idx += (ptrdiff_t)stride;
        }

        const float *out_base =
            output + (ptrdiff_t)pos * (ptrdiff_t)stride;
        vfloat32m1_t vout = __riscv_vlse32_v_f32m1(out_base, byte_stride, vl);
        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(sum, vl);
        vfloat32m1_t vsum =
            __riscv_vfredosum_vs_f32m1_f32m1(vout, vinit, vl);
        sum = __riscv_vfmv_f_s_f32m1_f32(vsum);

        pos += (int)vl;
    }

    return sum / (float)n;
}
