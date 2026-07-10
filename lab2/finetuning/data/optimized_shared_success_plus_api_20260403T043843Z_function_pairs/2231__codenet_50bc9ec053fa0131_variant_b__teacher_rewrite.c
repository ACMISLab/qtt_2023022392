/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2231
 * Dataset record id: teacher::codenet_50bc9ec053fa0131_variant_b::grounded_direct_v1
 * sample_id: codenet_50bc9ec053fa0131_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void tiled_neighborhood_smooth(const float *src, float *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    const int tile_size = 8;
    for (int br = 0; br < rows; br += tile_size) {
        int r_end = br + tile_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += tile_size) {
            int c_end = bc + tile_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    float weighted_sum = src[r * stride + c] * 4.0f;
                    float total_weight = 4.0f;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if ((dr == 0 && dc == 0) || cc < 0 || cc >= cols) {
                                continue;
                            }

                            float w = (dr == 0 || dc == 0) ? 1.0f : 0.5f;
                            weighted_sum += src[rr * stride + cc] * w;
                            total_weight += w;
                        }
                    }

                    dst[r * stride + c] = weighted_sum / total_weight;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighborhood_smooth(const float *src, float *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const float *src_row = src + (ptrdiff_t)r * (ptrdiff_t)stride;
        float *dst_row = dst + (ptrdiff_t)r * (ptrdiff_t)stride;

        if (cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                float weighted_sum = src_row[c] * 4.0f;
                float total_weight = 4.0f;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const float *nbr_row = src + (ptrdiff_t)rr * (ptrdiff_t)stride;

                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((dr == 0 && dc == 0) || cc < 0 || cc >= cols) {
                            continue;
                        }
                        float w = (dr == 0 || dc == 0) ? 1.0f : 0.5f;
                        weighted_sum += nbr_row[cc] * w;
                        total_weight += w;
                    }
                }

                dst_row[c] = weighted_sum / total_weight;
            }
            continue;
        }

        {
            int c = 0;
            float weighted_sum = src_row[c] * 4.0f;
            float total_weight = 4.0f;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const float *nbr_row = src + (ptrdiff_t)rr * (ptrdiff_t)stride;

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if ((dr == 0 && dc == 0) || cc < 0 || cc >= cols) {
                        continue;
                    }
                    float w = (dr == 0 || dc == 0) ? 1.0f : 0.5f;
                    weighted_sum += nbr_row[cc] * w;
                    total_weight += w;
                }
            }

            dst_row[c] = weighted_sum / total_weight;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

            vfloat32m1_t weighted_sum_v =
                __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(src_row + c, vl), 4.0f, vl);
            float total_weight = 4.0f;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const float *nbr_row = src + (ptrdiff_t)rr * (ptrdiff_t)stride;

                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    float w = (dr == 0 || dc == 0) ? 1.0f : 0.5f;
                    vfloat32m1_t n =
                        __riscv_vle32_v_f32m1(nbr_row + c + dc, vl);
                    weighted_sum_v =
                        __riscv_vfadd_vv_f32m1(weighted_sum_v, __riscv_vfmul_vf_f32m1(n, w, vl), vl);
                    total_weight += w;
                }
            }

            weighted_sum_v = __riscv_vfdiv_vf_f32m1(weighted_sum_v, total_weight, vl);
            __riscv_vse32_v_f32m1(dst_row + c, weighted_sum_v, vl);

            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            float weighted_sum = src_row[c_last] * 4.0f;
            float total_weight = 4.0f;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const float *nbr_row = src + (ptrdiff_t)rr * (ptrdiff_t)stride;

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_last + dc;
                    if ((dr == 0 && dc == 0) || cc < 0 || cc >= cols) {
                        continue;
                    }
                    float w = (dr == 0 || dc == 0) ? 1.0f : 0.5f;
                    weighted_sum += nbr_row[cc] * w;
                    total_weight += w;
                }
            }

            dst_row[c_last] = weighted_sum / total_weight;
        }
    }
}
