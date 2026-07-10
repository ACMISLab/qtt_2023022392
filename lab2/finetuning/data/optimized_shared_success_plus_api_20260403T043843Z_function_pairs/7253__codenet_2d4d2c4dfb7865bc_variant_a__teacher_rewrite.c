/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7253
 * Dataset record id: teacher::codenet_2d4d2c4dfb7865bc_variant_a::grounded_direct_v1
 * sample_id: codenet_2d4d2c4dfb7865bc_variant_a
 * split: test
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int reassign_stride_clusters(
    const float *values,
    int size,
    int stride,
    float *centers,
    int k,
    int *groups,
    float *cluster_sums,
    int *cluster_counts,
    float learning_rate,
    float *total_abs_error)
{
    int changed = 0;
    float err = 0.0f;

    if (total_abs_error) {
        *total_abs_error = 0.0f;
    }
    if (!values || !centers || !groups || !cluster_sums || !cluster_counts ||
        !total_abs_error || size <= 0 || stride <= 0 || k <= 0) {
        return 0;
    }

    for (int c = 0; c < k; ++c) {
        cluster_sums[c] = 0.0f;
        cluster_counts[c] = 0;
    }

    for (int i = 0; i < size; ++i) {
        float x = values[i * stride];
        int best = 0;
        float diff0 = x - centers[0];
        if (diff0 < 0.0f) {
            diff0 = -diff0;
        }
        float best_dist = diff0;

        for (int c = 1; c < k; ++c) {
            float d = x - centers[c];
            if (d < 0.0f) {
                d = -d;
            }
            if (d < best_dist) {
                best_dist = d;
                best = c;
            }
        }

        if (groups[i] != best) {
            groups[i] = best;
            changed += 1;
        }

        cluster_sums[best] += x;
        cluster_counts[best] += 1;
        err += best_dist;
    }

    for (int c = 0; c < k; ++c) {
        if (cluster_counts[c] > 0) {
            float mean = cluster_sums[c] / (float)cluster_counts[c];
            centers[c] += (mean - centers[c]) * learning_rate;
        }
    }

    *total_abs_error = err;
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reassign_stride_clusters(const float *values, int size, int stride, float *centers, int k, int *groups, float *cluster_sums, int *cluster_counts, float learning_rate, float *total_abs_error)
{
    int changed = 0;
    float err = 0.0f;

    if (total_abs_error) {
        *total_abs_error = 0.0f;
    }
    if (!values || !centers || !groups || !cluster_sums || !cluster_counts ||
        !total_abs_error || size <= 0 || stride <= 0 || k <= 0) {
        return 0;
    }

    for (int c = 0; c < k; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - c));
        __riscv_vse32_v_f32m1(cluster_sums + c, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
        __riscv_vse32_v_i32m1(cluster_counts + c, __riscv_vmv_v_x_i32m1(0, vl), vl);
        c += (int)vl;
    }

    for (int i = 0; i < size; ++i) {
        float x = values[(ptrdiff_t)i * (ptrdiff_t)stride];
        int best = 0;
        float diff0 = x - centers[0];
        if (diff0 < 0.0f) {
            diff0 = -diff0;
        }
        float best_dist = diff0;

        for (int c = 1; c < k; ++c) {
            float d = x - centers[c];
            if (d < 0.0f) {
                d = -d;
            }
            if (d < best_dist) {
                best_dist = d;
                best = c;
            }
        }

        if (groups[i] != best) {
            groups[i] = best;
            changed += 1;
        }

        cluster_sums[best] += x;
        cluster_counts[best] += 1;
        err += best_dist;
    }

    for (int c = 0; c < k; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - c));
        vint32m1_t vcnt = __riscv_vle32_v_i32m1(cluster_counts + c, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vcnt, 0, vl);
        if (__riscv_vcpop_m_b32(mpos, vl) != 0) {
            vfloat32m1_t vsum = __riscv_vle32_v_f32m1(cluster_sums + c, vl);
            vfloat32m1_t vcent = __riscv_vle32_v_f32m1(centers + c, vl);
            vfloat32m1_t vmean = __riscv_vfdiv_vv_f32m1(vsum, __riscv_vfcvt_f_x_v_f32m1(vcnt, vl), vl);
            vfloat32m1_t vnew = __riscv_vfmadd_vf_f32m1(__riscv_vfsub_vv_f32m1(vmean, vcent, vl), learning_rate, vcent, vl);
            __riscv_vse32_v_f32m1_m(mpos, centers + c, vnew, vl);
        }
        c += (int)vl;
    }

    *total_abs_error = err;
    return changed;
}
