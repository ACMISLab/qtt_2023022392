/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2340
 * Dataset record id: teacher::codenet_54f0fbfba79c1676_variant_a::grounded_direct_v1
 * sample_id: codenet_54f0fbfba79c1676_variant_a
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
int build_strided_turning_envelope(const float *samples, int n, int stride, float tolerance, int *keep, float *keep_sum)
{
    if (samples == 0 || keep == 0 || keep_sum == 0 || n <= 0 || stride <= 0) {
        if (keep_sum != 0) {
            *keep_sum = 0.0f;
        }
        return 0;
    }

    int k = 0;
    for (int i = 0; i < n; ++i) {
        while (k >= 2) {
            int a = keep[k - 2];
            int b = keep[k - 1];
            float ya = samples[a * stride];
            float yb = samples[b * stride];
            float yc = samples[i * stride];

            int dab = b - a;
            int dbc = i - b;
            int dac = i - a;

            double lhs = (double)(yb - ya) * (double)dbc;
            double rhs = (double)(yc - yb) * (double)dab;

            if (rhs <= lhs + (double)tolerance * (double)dac) {
                --k;
            } else {
                break;
            }
        }
        keep[k++] = i;
    }

    int pivot = k + 1;
    for (int i = n - 2; i >= 0; --i) {
        while (k >= pivot) {
            int a = keep[k - 2];
            int b = keep[k - 1];
            float ya = samples[a * stride];
            float yb = samples[b * stride];
            float yc = samples[i * stride];

            int dab = b - a;
            int dbc = i - b;
            int dac = i - a;

            double lhs = (double)(yb - ya) * (double)dbc;
            double rhs = (double)(yc - yb) * (double)dab;

            if (rhs <= lhs + (double)tolerance * (double)dac) {
                --k;
            } else {
                break;
            }
        }
        keep[k++] = i;
    }

    if (k > 1) {
        --k;
    }

    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += samples[keep[i] * stride];
    }
    *keep_sum = sum;
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_turning_envelope(const float *samples, int n, int stride, float tolerance, int *keep, float *keep_sum)
{
    if (samples == 0 || keep == 0 || keep_sum == 0 || n <= 0 || stride <= 0) {
        if (keep_sum != 0) {
            *keep_sum = 0.0f;
        }
        return 0;
    }

    const double tol = (double)tolerance;

    float sampled[n];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vy = __riscv_vlse32_v_f32m1(samples + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        __riscv_vse32_v_f32m1(sampled + i, vy, vl);
        i += (int)vl;
    }

    int k = 0;
    for (int i = 0; i < n; ++i) {
        while (k >= 2) {
            int a = keep[k - 2];
            int b = keep[k - 1];
            float ya = sampled[a];
            float yb = sampled[b];
            float yc = sampled[i];

            int dab = b - a;
            int dbc = i - b;
            int dac = i - a;

            double lhs = (double)(yb - ya) * (double)dbc;
            double rhs = (double)(yc - yb) * (double)dab;

            if (rhs <= lhs + tol * (double)dac) {
                --k;
            } else {
                break;
            }
        }
        keep[k++] = i;
    }

    int pivot = k + 1;
    for (int i = n - 2; i >= 0; --i) {
        while (k >= pivot) {
            int a = keep[k - 2];
            int b = keep[k - 1];
            float ya = sampled[a];
            float yb = sampled[b];
            float yc = sampled[i];

            int dab = b - a;
            int dbc = i - b;
            int dac = i - a;

            double lhs = (double)(yb - ya) * (double)dbc;
            double rhs = (double)(yc - yb) * (double)dab;

            if (rhs <= lhs + tol * (double)dac) {
                --k;
            } else {
                break;
            }
        }
        keep[k++] = i;
    }

    if (k > 1) {
        --k;
    }

    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += sampled[keep[i]];
    }
    *keep_sum = sum;
    return k;
}
