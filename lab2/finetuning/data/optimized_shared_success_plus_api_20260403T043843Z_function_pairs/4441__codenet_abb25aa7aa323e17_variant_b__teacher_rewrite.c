/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4441
 * Dataset record id: teacher::codenet_abb25aa7aa323e17_variant_b::grounded_direct_v1
 * sample_id: codenet_abb25aa7aa323e17_variant_b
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
void tiled_neighborhood_blur(const float *src, float *dst, int rows, int cols, int tile_h, int tile_w)
{
    if (rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    for (int tr = 0; tr < rows; tr += tile_h) {
        int r_end = tr + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int tc = 0; tc < cols; tc += tile_w) {
            int c_end = tc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = tr; r < r_end; ++r) {
                float *out_row = dst + r * cols;

                for (int c = tc; c < c_end; ++c) {
                    float sum = 0.0f;
                    int count = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const float *in_row = src + rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += in_row[cc];
                            ++count;
                        }
                    }

                    out_row[c] = sum / (float)count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighborhood_blur(const float *src, float *dst, int rows, int cols, int tile_h, int tile_w)
{
    if (rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    for (int tr = 0; tr < rows; tr += tile_h) {
        int r_end = tr + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int tc = 0; tc < cols; tc += tile_w) {
            int c_end = tc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = tr; r < r_end; ++r) {
                float *out_row = dst + r * cols;

                if (r > 0 && r < rows - 1) {
                    int vec_start = tc > 1 ? tc : 1;
                    int vec_end = c_end < (cols - 1) ? c_end : (cols - 1);

                    for (int c = tc; c < vec_start; ++c) {
                        float sum = 0.0f;
                        int count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            const float *in_row = src + rr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) continue;
                                sum += in_row[cc];
                                ++count;
                            }
                        }
                        out_row[c] = sum / (float)count;
                    }

                    if (vec_start < vec_end) {
                        const float *row_m1 = src + (r - 1) * cols;
                        const float *row_0 = src + r * cols;
                        const float *row_p1 = src + (r + 1) * cols;

                        int c = vec_start;
                        while (c < vec_end) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                            vfloat32m1_t a0 = __riscv_vle32_v_f32m1(row_m1 + c - 1, vl);
                            vfloat32m1_t a1 = __riscv_vle32_v_f32m1(row_m1 + c, vl);
                            vfloat32m1_t a2 = __riscv_vle32_v_f32m1(row_m1 + c + 1, vl);
                            vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_0 + c - 1, vl);
                            vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_0 + c, vl);
                            vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_0 + c + 1, vl);
                            vfloat32m1_t d0 = __riscv_vle32_v_f32m1(row_p1 + c - 1, vl);
                            vfloat32m1_t d1 = __riscv_vle32_v_f32m1(row_p1 + c, vl);
                            vfloat32m1_t d2 = __riscv_vle32_v_f32m1(row_p1 + c + 1, vl);

                            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a0, a1, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, a2, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, d0, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, d1, vl);
                            sum = __riscv_vfadd_vv_f32m1(sum, d2, vl);

                            vfloat32m1_t avg = __riscv_vfdiv_vf_f32m1(sum, 9.0f, vl);
                            __riscv_vse32_v_f32m1(out_row + c, avg, vl);
                            c += (int)vl;
                        }
                    }

                    for (int c = vec_end; c < c_end; ++c) {
                        float sum = 0.0f;
                        int count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            const float *in_row = src + rr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) continue;
                                sum += in_row[cc];
                                ++count;
                            }
                        }
                        out_row[c] = sum / (float)count;
                    }
                } else {
                    for (int c = tc; c < c_end; ++c) {
                        float sum = 0.0f;
                        int count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            const float *in_row = src + rr * cols;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) continue;
                                sum += in_row[cc];
                                ++count;
                            }
                        }
                        out_row[c] = sum / (float)count;
                    }
                }
            }
        }
    }
}
