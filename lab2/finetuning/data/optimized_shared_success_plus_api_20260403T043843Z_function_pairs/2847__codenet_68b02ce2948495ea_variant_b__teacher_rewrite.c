/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2847
 * Dataset record id: teacher::codenet_68b02ce2948495ea_variant_b::grounded_direct_v1
 * sample_id: codenet_68b02ce2948495ea_variant_b
 * split: train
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
int refine_grid_clusters(
    int rows,
    int cols,
    int k,
    const float grid[rows][cols],
    float centers[k][3],
    int labels[rows][cols]
) {
    if (rows <= 0 || cols <= 0 || k <= 0) {
        return 0;
    }

    float sum_r[k];
    float sum_c[k];
    float sum_v[k];
    int count[k];

    for (int t = 0; t < k; ++t) {
        sum_r[t] = 0.0f;
        sum_c[t] = 0.0f;
        sum_v[t] = 0.0f;
        count[t] = 0;
    }

    int changed = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float local_sum = 0.0f;
            int local_n = 0;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local_sum += grid[rr][cc];
                    ++local_n;
                }
            }

            float local_mean = local_sum / (float)local_n;

            int best = 0;
            float dr = (float)r - centers[0][0];
            float dc = (float)c - centers[0][1];
            float dv = local_mean - centers[0][2];
            float best_dist = dr * dr + dc * dc + 0.5f * dv * dv;

            for (int t = 1; t < k; ++t) {
                dr = (float)r - centers[t][0];
                dc = (float)c - centers[t][1];
                dv = local_mean - centers[t][2];
                float dist = dr * dr + dc * dc + 0.5f * dv * dv;
                if (dist < best_dist) {
                    best_dist = dist;
                    best = t;
                }
            }

            if (labels[r][c] != best) {
                ++changed;
                labels[r][c] = best;
            }

            sum_r[best] += (float)r;
            sum_c[best] += (float)c;
            sum_v[best] += local_mean;
            ++count[best];
        }
    }

    for (int t = 0; t < k; ++t) {
        if (count[t] > 0) {
            float inv = 1.0f / (float)count[t];
            centers[t][0] = sum_r[t] * inv;
            centers[t][1] = sum_c[t] * inv;
            centers[t][2] = sum_v[t] * inv;
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_grid_clusters(int rows, int cols, int k, const float grid[rows][cols], float centers[k][3], int labels[rows][cols])
{
    if (rows <= 0 || cols <= 0 || k <= 0) {
        return 0;
    }

    const float inv9 = 1.0f / 9.0f;
    const float inv6 = 1.0f / 6.0f;

    float sum_r[k];
    float sum_c[k];
    float sum_v[k];
    int count[k];

    for (int t = 0; t < k; ++t) {
        sum_r[t] = 0.0f;
        sum_c[t] = 0.0f;
        sum_v[t] = 0.0f;
        count[t] = 0;
    }

    int changed = 0;

    for (int r = 0; r < rows; ++r) {
        float local_mean_row[cols];

        if (r > 0 && r < rows - 1 && cols > 2) {
            const float *rowm1 = grid[r - 1];
            const float *row0 = grid[r];
            const float *rowp1 = grid[r + 1];
            {
                float local_sum =
                    rowm1[0] + rowm1[1] +
                    row0[0] + row0[1] +
                    rowp1[0] + rowp1[1];
                local_mean_row[0] = local_sum * inv6;
            }

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vfloat32m1_t a0 = __riscv_vle32_v_f32m1(&rowm1[c - 1], vl);
                vfloat32m1_t a1 = __riscv_vle32_v_f32m1(&rowm1[c], vl);
                vfloat32m1_t a2 = __riscv_vle32_v_f32m1(&rowm1[c + 1], vl);
                vfloat32m1_t b0 = __riscv_vle32_v_f32m1(&row0[c - 1], vl);
                vfloat32m1_t b1 = __riscv_vle32_v_f32m1(&row0[c], vl);
                vfloat32m1_t b2 = __riscv_vle32_v_f32m1(&row0[c + 1], vl);
                vfloat32m1_t d0 = __riscv_vle32_v_f32m1(&rowp1[c - 1], vl);
                vfloat32m1_t d1 = __riscv_vle32_v_f32m1(&rowp1[c], vl);
                vfloat32m1_t d2 = __riscv_vle32_v_f32m1(&rowp1[c + 1], vl);

                vfloat32m1_t s = __riscv_vfadd_vv_f32m1(a0, a1, vl);
                s = __riscv_vfadd_vv_f32m1(s, a2, vl);
                s = __riscv_vfadd_vv_f32m1(s, b0, vl);
                s = __riscv_vfadd_vv_f32m1(s, b1, vl);
                s = __riscv_vfadd_vv_f32m1(s, b2, vl);
                s = __riscv_vfadd_vv_f32m1(s, d0, vl);
                s = __riscv_vfadd_vv_f32m1(s, d1, vl);
                s = __riscv_vfadd_vv_f32m1(s, d2, vl);

                vfloat32m1_t m = __riscv_vfmul_vf_f32m1(s, inv9, vl);
                __riscv_vse32_v_f32m1(&local_mean_row[c], m, vl);

                c += (int)vl;
            }

            {
                int c1 = cols - 1;
                float local_sum =
                    rowm1[c1 - 1] + rowm1[c1] +
                    row0[c1 - 1] + row0[c1] +
                    rowp1[c1 - 1] + rowp1[c1];
                local_mean_row[c1] = local_sum * inv6;
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                float local_sum = 0.0f;
                int local_n = 0;

                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        local_sum += grid[rr][cc];
                        ++local_n;
                    }
                }

                local_mean_row[c] = local_sum / (float)local_n;
            }
        }

        for (int c = 0; c < cols; ++c) {
            float local_mean = local_mean_row[c];

            int best = 0;
            float dr = (float)r - centers[0][0];
            float dc = (float)c - centers[0][1];
            float dv = local_mean - centers[0][2];
            float best_dist = dr * dr + dc * dc + 0.5f * dv * dv;

            for (int t = 1; t < k; ++t) {
                dr = (float)r - centers[t][0];
                dc = (float)c - centers[t][1];
                dv = local_mean - centers[t][2];
                float dist = dr * dr + dc * dc + 0.5f * dv * dv;
                if (dist < best_dist) {
                    best_dist = dist;
                    best = t;
                }
            }

            if (labels[r][c] != best) {
                ++changed;
                labels[r][c] = best;
            }

            sum_r[best] += (float)r;
            sum_c[best] += (float)c;
            sum_v[best] += local_mean;
            ++count[best];
        }
    }

    for (int t = 0; t < k; ++t) {
        if (count[t] > 0) {
            float inv = 1.0f / (float)count[t];
            centers[t][0] = sum_r[t] * inv;
            centers[t][1] = sum_c[t] * inv;
            centers[t][2] = sum_v[t] * inv;
        }
    }

    return changed;
}
