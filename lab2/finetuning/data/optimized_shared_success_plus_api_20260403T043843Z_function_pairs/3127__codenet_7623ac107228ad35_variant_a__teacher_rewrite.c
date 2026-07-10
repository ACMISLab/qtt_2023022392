/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3127
 * Dataset record id: teacher::codenet_7623ac107228ad35_variant_a::grounded_direct_v1
 * sample_id: codenet_7623ac107228ad35_variant_a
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
int prune_and_reduce_stride(const float *src, int n, int *mask, float threshold, float *reduction) {
    if (!src || !mask || !reduction || n <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    if (n > 0) {
        mask[0] = 0;
    }
    if (n > 1) {
        mask[1] = 0;
    }

    for (int i = 4; i < n; i += 2) {
        mask[i] = 0;
    }

    for (int i = 3; (long long)i * i < n; i += 2) {
        if (mask[i] == 0) {
            continue;
        }

        float center = src[i];
        float left = src[i - 1];
        float right = (i + 1 < n) ? src[i + 1] : center;
        float contrast = center - 0.5f * (left + right);

        if (contrast < threshold) {
            long long start = (long long)i * i;
            for (long long j = start; j < n; j += 2LL * i) {
                mask[(int)j] = 0;
            }
        }
    }

    float sum = 0.0f;
    int kept = 0;
    for (int i = 1; i < n; i += 2) {
        if (mask[i]) {
            float v = src[i];
            if (i + 2 < n && src[i + 2] > v) {
                v = 0.5f * (v + src[i + 2]);
            }
            sum += v;
            kept++;
        }
    }

    *reduction = sum;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_and_reduce_stride(const float *src, int n, int *mask, float threshold, float *reduction)
{
    if (!src || !mask || !reduction || n <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    if (n > 0) {
        mask[0] = 0;
    }
    if (n > 1) {
        mask[1] = 0;
    }

    for (int i = 4; i < n; i += 2) {
        mask[i] = 0;
    }

    for (int i = 3; (long long)i * i < n; i += 2) {
        if (mask[i] == 0) {
            continue;
        }

        float center = src[i];
        float left = src[i - 1];
        float right = (i + 1 < n) ? src[i + 1] : center;
        float contrast = center - 0.5f * (left + right);

        if (contrast < threshold) {
            long long start = (long long)i * i;
            for (long long j = start; j < n; j += 2LL * i) {
                mask[(int)j] = 0;
            }
        }
    }

    float kept_vals[n];
    int kept = 0;
    for (int i = 1; i < n; i += 2) {
        if (mask[i]) {
            float v = src[i];
            if (i + 2 < n && src[i + 2] > v) {
                v = 0.5f * (v + src[i + 2]);
            }
            kept_vals[kept++] = v;
        }
    }

    float sum = 0.0f;
    if (kept) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)kept);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        size_t offset = 0;
        for (; offset + vlmax <= (size_t)kept; offset += vlmax) {
            vfloat32m1_t vv = __riscv_vle32_v_f32m1(kept_vals + offset, vlmax);
            vacc = __riscv_vfadd_vv_f32m1(vacc, vv, vlmax);
        }

        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(
            vacc, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
        __riscv_vse32_v_f32m1(&sum, vred, 1);

        for (; offset < (size_t)kept; ++offset) {
            sum += kept_vals[offset];
        }
    }

    *reduction = sum;
    return kept;
}
