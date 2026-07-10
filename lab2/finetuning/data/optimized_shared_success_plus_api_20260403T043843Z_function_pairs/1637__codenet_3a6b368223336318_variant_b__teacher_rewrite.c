/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1637
 * Dataset record id: teacher::codenet_3a6b368223336318_variant_b::grounded_direct_v1
 * sample_id: codenet_3a6b368223336318_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int weighted_neighborhood_filter(const int *src, int rows, int cols, int radius, int threshold, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int hot_count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long weighted_sum = 0;
            int weight_total = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int abs_dr = dr < 0 ? -dr : dr;
                int row_weight = radius + 1 - abs_dr;
                const int *row_ptr = src + rr * cols;

                for (int dc = -radius; dc <= radius; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int abs_dc = dc < 0 ? -dc : dc;
                    int w = row_weight * (radius + 1 - abs_dc);
                    weighted_sum += (long long)row_ptr[cc] * (long long)w;
                    weight_total += w;
                }
            }

            int idx = r * cols + c;
            dst[idx] = (weight_total > 0) ? (int)(weighted_sum / weight_total) : 0;
            if (dst[idx] >= threshold) {
                ++hot_count;
            }
        }
    }

    return hot_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weighted_neighborhood_filter(const int *src, int rows, int cols, int radius, int threshold, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int hot_count = 0;

    const int interior_row_start = radius;
    const int interior_row_end = rows - radius;
    const int interior_col_start = radius;
    const int interior_col_end = cols - radius;

    int weight_total_const = 0;
    for (int dr = -radius; dr <= radius; ++dr) {
        int abs_dr = (dr < 0) ? -dr : dr;
        int row_weight = radius + 1 - abs_dr;
        for (int dc = -radius; dc <= radius; ++dc) {
            int abs_dc = (dc < 0) ? -dc : dc;
            int w = row_weight * (radius + 1 - abs_dc);
            weight_total_const += w;
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int row_interior = (r >= interior_row_start) && (r < interior_row_end);

        if (!row_interior || interior_col_start >= interior_col_end) {
            for (int c = 0; c < cols; ++c) {
                long long weighted_sum = 0;
                int weight_total = 0;

                for (int dr = -radius; dr <= radius; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    int abs_dr = (dr < 0) ? -dr : dr;
                    int row_weight = radius + 1 - abs_dr;
                    const int *row_ptr = src + rr * cols;

                    for (int dc = -radius; dc <= radius; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }

                        int abs_dc = (dc < 0) ? -dc : dc;
                        int w = row_weight * (radius + 1 - abs_dc);
                        weighted_sum += (long long)row_ptr[cc] * (long long)w;
                        weight_total += w;
                    }
                }

                int idx = r * cols + c;
                int out = (weight_total > 0) ? (int)(weighted_sum / weight_total) : 0;
                dst[idx] = out;
                if (out >= threshold) {
                    ++hot_count;
                }
            }
            continue;
        }

        for (int c = 0; c < interior_col_start; ++c) {
            long long weighted_sum = 0;
            int weight_total = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int abs_dr = (dr < 0) ? -dr : dr;
                int row_weight = radius + 1 - abs_dr;
                const int *row_ptr = src + rr * cols;

                for (int dc = -radius; dc <= radius; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int abs_dc = (dc < 0) ? -dc : dc;
                    int w = row_weight * (radius + 1 - abs_dc);
                    weighted_sum += (long long)row_ptr[cc] * (long long)w;
                    weight_total += w;
                }
            }

            int idx = r * cols + c;
            int out = (weight_total > 0) ? (int)(weighted_sum / weight_total) : 0;
            dst[idx] = out;
            if (out >= threshold) {
                ++hot_count;
            }
        }

        int c = interior_col_start;
        if (weight_total_const > 0) {
            while (c < interior_col_end) {
                size_t avl = (size_t)(interior_col_end - c);
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

                for (int dr = -radius; dr <= radius; ++dr) {
                    int abs_dr = (dr < 0) ? -dr : dr;
                    int row_weight = radius + 1 - abs_dr;

                    const int32_t *row_ptr32 = (const int32_t *)(src + (r + dr) * cols);

                    for (int dc = -radius; dc <= radius; ++dc) {
                        int abs_dc = (dc < 0) ? -dc : dc;
                        int w = row_weight * (radius + 1 - abs_dc);

                        const int32_t *p = row_ptr32 + (c + dc);
                        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                        vsum = __riscv_vwmacc_vx_i64m2(vsum, (int32_t)w, v, vl);
                    }
                }

                vint64m2_t vq = __riscv_vdiv_vx_i64m2(vsum, (int64_t)weight_total_const, vl);
                vint32m1_t vout = __riscv_vnsra_wx_i32m1(vq, 0, vl);

                __riscv_vse32_v_i32m1((int32_t *)(dst + (r * cols + c)), vout, vl);

                vbool32_t mhot = __riscv_vmsge_vx_i32m1_b32(vout, threshold, vl);
                hot_count += (int)__riscv_vcpop_m_b32(mhot, vl);

                c += (int)vl;
            }
        } else {
            while (c < interior_col_end) {
                size_t avl = (size_t)(interior_col_end - c);
                size_t vl = __riscv_vsetvl_e32m1(avl);
                vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + (r * cols + c)), vout, vl);
                if (0 >= threshold) {
                    hot_count += (int)vl;
                }
                c += (int)vl;
            }
        }

        for (int cc = interior_col_end; cc < cols; ++cc) {
            long long weighted_sum = 0;
            int weight_total = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int abs_dr = (dr < 0) ? -dr : dr;
                int row_weight = radius + 1 - abs_dr;
                const int *row_ptr = src + rr * cols;

                for (int dc = -radius; dc <= radius; ++dc) {
                    int ccc = cc + dc;
                    if (ccc < 0 || ccc >= cols) {
                        continue;
                    }

                    int abs_dc = (dc < 0) ? -dc : dc;
                    int w = row_weight * (radius + 1 - abs_dc);
                    weighted_sum += (long long)row_ptr[ccc] * (long long)w;
                    weight_total += w;
                }
            }

            int idx = r * cols + cc;
            int out = (weight_total > 0) ? (int)(weighted_sum / weight_total) : 0;
            dst[idx] = out;
            if (out >= threshold) {
                ++hot_count;
            }
        }
    }

    return hot_count;
}
