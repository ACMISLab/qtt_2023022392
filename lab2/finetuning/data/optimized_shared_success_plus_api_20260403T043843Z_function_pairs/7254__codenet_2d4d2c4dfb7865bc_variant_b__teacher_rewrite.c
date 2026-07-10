/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7254
 * Dataset record id: teacher::codenet_2d4d2c4dfb7865bc_variant_b::grounded_direct_v1
 * sample_id: codenet_2d4d2c4dfb7865bc_variant_b
 * split: test
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
int refine_grid_clusters(const float *values,
                         int rows,
                         int cols,
                         int k,
                         float *centroids,
                         int *labels,
                         float *cluster_sums,
                         int *cluster_counts)
{
    int changed = 0;

    if (!values || !centroids || !labels || !cluster_sums || !cluster_counts ||
        rows <= 0 || cols <= 0 || k <= 0) {
        return 0;
    }

    for (int g = 0; g < k; ++g) {
        cluster_sums[g] = 0.0f;
        cluster_counts[g] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float local_sum = 0.0f;
            int local_count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const float *row_ptr = values + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += row_ptr[cc];
                    ++local_count;
                }
            }

            float feature = local_sum / (float)local_count;
            int best_group = 0;
            float d0 = feature - centroids[0];
            float best_dist = d0 * d0;

            for (int g = 1; g < k; ++g) {
                float d = feature - centroids[g];
                float dist = d * d;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_group = g;
                }
            }

            int idx = r * cols + c;
            if (labels[idx] != best_group) {
                ++changed;
            }
            labels[idx] = best_group;
            cluster_sums[best_group] += feature;
            cluster_counts[best_group] += 1;
        }
    }

    for (int g = 0; g < k; ++g) {
        if (cluster_counts[g] > 0) {
            centroids[g] = cluster_sums[g] / (float)cluster_counts[g];
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_grid_clusters(const float *values, int rows, int cols, int k, float *centroids, int *labels, float *cluster_sums, int *cluster_counts)
{
    int changed = 0;

    if (!values || !centroids || !labels || !cluster_sums || !cluster_counts ||
        rows <= 0 || cols <= 0 || k <= 0) {
        return 0;
    }

    for (int g = 0; g < k; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - g));
        __riscv_vse32_v_f32m1(cluster_sums + g, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
        __riscv_vse32_v_i32m1(cluster_counts + g, __riscv_vmv_v_x_i32m1(0, vl), vl);
        g += (int)vl;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float local_sum = 0.0f;
            int local_count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const float *row_ptr = values + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += row_ptr[cc];
                    ++local_count;
                }
            }

            float feature = local_sum / (float)local_count;
            int best_group = 0;
            float d0 = feature - centroids[0];
            float best_dist = d0 * d0;

            for (int g = 1; g < k; ++g) {
                float d = feature - centroids[g];
                float dist = d * d;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_group = g;
                }
            }

            int idx = r * cols + c;
            if (labels[idx] != best_group) {
                ++changed;
            }
            labels[idx] = best_group;
            cluster_sums[best_group] += feature;
            cluster_counts[best_group] += 1;
        }
    }

    for (int g = 0; g < k; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - g));
        vint32m1_t vcnt = __riscv_vle32_v_i32m1(cluster_counts + g, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vcnt, 0, vl);
        if (__riscv_vcpop_m_b32(mpos, vl) != 0) {
            vfloat32m1_t vsum = __riscv_vle32_v_f32m1(cluster_sums + g, vl);
            vfloat32m1_t vmean = __riscv_vfdiv_vv_f32m1(vsum, __riscv_vfcvt_f_x_v_f32m1(vcnt, vl), vl);
            __riscv_vse32_v_f32m1_m(mpos, centroids + g, vmean, vl);
        }
        g += (int)vl;
    }

    return changed;
}
