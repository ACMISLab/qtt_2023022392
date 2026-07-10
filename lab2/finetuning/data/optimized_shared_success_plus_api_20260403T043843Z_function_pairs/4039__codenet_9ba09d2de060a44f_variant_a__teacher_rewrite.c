/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4039
 * Dataset record id: teacher::codenet_9ba09d2de060a44f_variant_a::grounded_direct_v1
 * sample_id: codenet_9ba09d2de060a44f_variant_a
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
int build_strided_lower_chain(const float *samples, int n, int stride, float eps,
                              int *chain_idx, float *chain_val, int out_cap, float *chain_sum)
{
    if (chain_sum) {
        *chain_sum = 0.0f;
    }
    if (!samples || !chain_idx || !chain_val || n <= 0 || stride <= 0 || out_cap <= 0) {
        return 0;
    }

    int k = 0;
    int i = 0;
    while (i < n) {
        if (k >= out_cap) {
            break;
        }

        chain_idx[k] = i;
        chain_val[k] = samples[i];
        ++k;

        while (k >= 3) {
            int a = k - 3;
            int b = k - 2;
            int c = k - 1;

            float dx1 = (float)(chain_idx[b] - chain_idx[a]);
            float dy1 = chain_val[b] - chain_val[a];
            float dx2 = (float)(chain_idx[c] - chain_idx[b]);
            float dy2 = chain_val[c] - chain_val[b];

            if (dy1 * dx2 - dy2 * dx1 >= -eps) {
                chain_idx[b] = chain_idx[c];
                chain_val[b] = chain_val[c];
                --k;
            } else {
                break;
            }
        }

        i += stride;
    }

    float sum = 0.0f;
    i = 0;
    while (i < k) {
        sum += chain_val[i];
        ++i;
    }
    if (chain_sum) {
        *chain_sum = sum;
    }
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_lower_chain(const float *samples, int n, int stride, float eps, int *chain_idx, float *chain_val, int out_cap, float *chain_sum)
{
    if (chain_sum) {
        *chain_sum = 0.0f;
    }
    if (!samples || !chain_idx || !chain_val || n <= 0 || stride <= 0 || out_cap <= 0) {
        return 0;
    }

    int k = 0;
    const float neg_eps = -eps;
    for (int i = 0; i < n && k < out_cap; i += stride) {
        chain_idx[k] = i;
        chain_val[k] = samples[i];
        ++k;

        while (k >= 3) {
            int a = k - 3;
            int b = k - 2;
            int c = k - 1;

            float dx1 = (float)(chain_idx[b] - chain_idx[a]);
            float dy1 = chain_val[b] - chain_val[a];
            float dx2 = (float)(chain_idx[c] - chain_idx[b]);
            float dy2 = chain_val[c] - chain_val[b];

            if (dy1 * dx2 - dy2 * dx1 >= neg_eps) {
                chain_idx[b] = chain_idx[c];
                chain_val[b] = chain_val[c];
                --k;
            } else {
                break;
            }
        }
    }

    float sum = 0.0f;
    if (k > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
        vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

        size_t idx = 0;
        size_t len = (size_t)k;
        while (idx + vlmax <= len) {
            vfloat32m4_t v = __riscv_vle32_v_f32m4(chain_val + idx, vlmax);
            vacc = __riscv_vfadd_vv_f32m4(vacc, v, vlmax);
            idx += vlmax;
        }

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredosum_vs_f32m4_f32m1(vacc, vinit, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);

        while (idx < len) {
            sum += chain_val[idx];
            ++idx;
        }
    }

    if (chain_sum) {
        *chain_sum = sum;
    }
    return k;
}
