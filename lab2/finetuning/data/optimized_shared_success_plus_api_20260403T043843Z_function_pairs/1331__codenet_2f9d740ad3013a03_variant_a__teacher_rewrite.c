/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1331
 * Dataset record id: teacher::codenet_2f9d740ad3013a03_variant_a::grounded_direct_v1
 * sample_id: codenet_2f9d740ad3013a03_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void strided_window_filter(const float *x, const float *kernel, float *y, int count, int stride, int taps, float clamp) {
    if (!x || !kernel || !y || count <= 0 || stride <= 0 || taps <= 0) {
        return;
    }

    float running = 0.0f;
    for (int i = 0; i < count; ++i) {
        int base = i * stride;
        float acc = 0.0f;

        for (int k = 0; k < taps; ++k) {
            acc += x[base + k] * kernel[k];
        }

        running += acc;
        if (running > clamp) {
            y[i] = clamp + 0.25f * (running - clamp);
            running -= 0.5f * (running - clamp);
        } else if (running < -clamp) {
            y[i] = -clamp + 0.25f * (running + clamp);
            running -= 0.5f * (running + clamp);
        } else {
            y[i] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void strided_window_filter(const float *x, const float *kernel, float *y, int count, int stride, int taps, float clamp)
{
    if (!x || !kernel || !y || count <= 0 || stride <= 0 || taps <= 0) {
        return;
    }

    float running = 0.0f;
    ptrdiff_t row_stride = (ptrdiff_t)stride;

    for (int i = 0; i < count; ++i) {
        const float *xp = x + (ptrdiff_t)i * row_stride;

        size_t k = 0;
        size_t K = (size_t)taps;
        size_t vl = __riscv_vsetvl_e32m1(K);

        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        for (; k + vl <= K; k += vl) {
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(xp + k, vl);
            vfloat32m1_t vk = __riscv_vle32_v_f32m1(kernel + k, vl);
            vacc = __riscv_vfmacc_vv_f32m1(vacc, vx, vk, vl);
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vl);
        float acc = 0.0f;
        __riscv_vse32_v_f32m1(&acc, vred, 1);

        for (; k < K; ++k) {
            acc += xp[k] * kernel[k];
        }

        running += acc;
        if (running > clamp) {
            float d = running - clamp;
            y[i] = clamp + 0.25f * d;
            running -= 0.5f * d;
        } else if (running < -clamp) {
            float d = running + clamp;
            y[i] = -clamp + 0.25f * d;
            running -= 0.5f * d;
        } else {
            y[i] = acc;
        }
    }
}
