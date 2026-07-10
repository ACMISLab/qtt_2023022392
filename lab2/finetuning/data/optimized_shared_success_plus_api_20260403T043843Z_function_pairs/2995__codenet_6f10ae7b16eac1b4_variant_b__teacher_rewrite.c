/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2995
 * Dataset record id: teacher::codenet_6f10ae7b16eac1b4_variant_b::grounded_direct_v1
 * sample_id: codenet_6f10ae7b16eac1b4_variant_b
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
int triangle_neighborhood_average(const float vx[3], const float vy[3], const float *src, int rows, int cols, float *dst) {
    if (!vx || !vy || !src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int inside_count = 0;

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    float px = (float)c + 0.5f;
                    float py = (float)r + 0.5f;
                    int inside = 1;

                    for (int i = 0; i < 3; ++i) {
                        int j = (i + 1) % 3;
                        int k = (i + 2) % 3;

                        float ex = vx[j] - vx[i];
                        float ey = vy[j] - vy[i];
                        float cross_ref = ex * (vy[k] - vy[i]) - ey * (vx[k] - vx[i]);
                        float cross_p = ex * (py - vy[i]) - ey * (px - vx[i]);

                        if ((cross_ref > 0.0f && cross_p < 0.0f) || (cross_ref < 0.0f && cross_p > 0.0f)) {
                            inside = 0;
                            break;
                        }
                    }

                    if (inside) {
                        float sum = 0.0f;
                        int count = 0;

                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;

                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) continue;

                                sum += src[rr * cols + cc];
                                ++count;
                            }
                        }

                        dst[r * cols + c] = sum / (float)count;
                        ++inside_count;
                    } else {
                        dst[r * cols + c] = 0.0f;
                    }
                }
            }
        }
    }

    return inside_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int triangle_neighborhood_average(const float vx[3], const float vy[3], const float *src, int rows, int cols, float *dst) {
    if (!vx || !vy || !src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    {
        int r0 = 0;
        for (int c = 0; c < cols; ++c) {
            float sum = 0.0f;
            int count = 0;
            for (int dr = 0; dr <= 1; ++dr) {
                int rr = r0 + dr;
                if ((unsigned)rr >= (unsigned)rows) continue;
                int base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if ((unsigned)cc >= (unsigned)cols) continue;
                    sum += src[base + cc];
                    ++count;
                }
            }
            dst[c] = sum / (float)count;
        }

        if (rows > 1) {
            int r1 = rows - 1;
            float *drow = dst + (ptrdiff_t)r1 * cols;
            for (int c = 0; c < cols; ++c) {
                float sum = 0.0f;
                int count = 0;
                for (int dr = -1; dr <= 0; ++dr) {
                    int rr = r1 + dr;
                    if ((unsigned)rr >= (unsigned)rows) continue;
                    int base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if ((unsigned)cc >= (unsigned)cols) continue;
                        sum += src[base + cc];
                        ++count;
                    }
                }
                drow[c] = sum / (float)count;
            }
        }

        for (int r = 1; r + 1 < rows; ++r) {
            float sum = 0.0f;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                int base = rr * cols;
                for (int dc = 0; dc <= 1; ++dc) {
                    int cc = dc;
                    if ((unsigned)cc >= (unsigned)cols) continue;
                    sum += src[base + cc];
                    ++count;
                }
            }
            dst[(ptrdiff_t)r * cols] = sum / (float)count;

            if (cols > 1) {
                int c1 = cols - 1;
                sum = 0.0f;
                count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    int base = rr * cols;
                    for (int dc = -1; dc <= 0; ++dc) {
                        int cc = c1 + dc;
                        if ((unsigned)cc >= (unsigned)cols) continue;
                        sum += src[base + cc];
                        ++count;
                    }
                }
                dst[(ptrdiff_t)r * cols + c1] = sum / (float)count;
            }
        }
    }

    if (rows > 2 && cols > 2) {
        const float inv9 = 1.0f / 9.0f;
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                const float *row0 = src + (r - 1) * cols + (c - 1);
                const float *row1 = src + r * cols + (c - 1);
                const float *row2 = src + (r + 1) * cols + (c - 1);

                vfloat32m1_t r0a = __riscv_vle32_v_f32m1(row0, vl);
                vfloat32m1_t r0b = __riscv_vle32_v_f32m1(row0 + 1, vl);
                vfloat32m1_t r0c = __riscv_vle32_v_f32m1(row0 + 2, vl);
                vfloat32m1_t s0 = __riscv_vfadd_vv_f32m1(r0a, r0b, vl);
                s0 = __riscv_vfadd_vv_f32m1(s0, r0c, vl);

                vfloat32m1_t r1a = __riscv_vle32_v_f32m1(row1, vl);
                vfloat32m1_t r1b = __riscv_vle32_v_f32m1(row1 + 1, vl);
                vfloat32m1_t r1c = __riscv_vle32_v_f32m1(row1 + 2, vl);
                vfloat32m1_t s1 = __riscv_vfadd_vv_f32m1(r1a, r1b, vl);
                s1 = __riscv_vfadd_vv_f32m1(s1, r1c, vl);

                vfloat32m1_t r2a = __riscv_vle32_v_f32m1(row2, vl);
                vfloat32m1_t r2b = __riscv_vle32_v_f32m1(row2 + 1, vl);
                vfloat32m1_t r2c = __riscv_vle32_v_f32m1(row2 + 2, vl);
                vfloat32m1_t s2 = __riscv_vfadd_vv_f32m1(r2a, r2b, vl);
                s2 = __riscv_vfadd_vv_f32m1(s2, r2c, vl);

                vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(s0, s1, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, s2, vl);
                vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, inv9, vl);

                __riscv_vse32_v_f32m1(dst + r * cols + c, avg, vl);
                c += (int)vl;
            }
        }
    }

    int inside_count = 0;
    float ex0 = vx[1] - vx[0];
    float ey0 = vy[1] - vy[0];
    float ex1 = vx[2] - vx[1];
    float ey1 = vy[2] - vy[1];
    float ex2 = vx[0] - vx[2];
    float ey2 = vy[0] - vy[2];
    float cross_ref0 = ex0 * (vy[2] - vy[0]) - ey0 * (vx[2] - vx[0]);
    float cross_ref1 = ex1 * (vy[0] - vy[1]) - ey1 * (vx[0] - vx[1]);
    float cross_ref2 = ex2 * (vy[1] - vy[2]) - ey2 * (vx[1] - vx[2]);
    for (int r = 0; r < rows; ++r) {
        float py = (float)r + 0.5f;
        float c0 = ex0 * (py - vy[0]) + ey0 * vx[0];
        float c1 = ex1 * (py - vy[1]) + ey1 * vx[1];
        float c2 = ex2 * (py - vy[2]) + ey2 * vx[2];
        for (int c = 0; c < cols; ++c) {
            float px = (float)c + 0.5f;
            int inside = 1;
            float cross_p0 = c0 - ey0 * px;
            if ((cross_ref0 > 0.0f && cross_p0 < 0.0f) || (cross_ref0 < 0.0f && cross_p0 > 0.0f)) {
                inside = 0;
            } else {
                float cross_p1 = c1 - ey1 * px;
                if ((cross_ref1 > 0.0f && cross_p1 < 0.0f) || (cross_ref1 < 0.0f && cross_p1 > 0.0f)) {
                    inside = 0;
                } else {
                    float cross_p2 = c2 - ey2 * px;
                    if ((cross_ref2 > 0.0f && cross_p2 < 0.0f) || (cross_ref2 < 0.0f && cross_p2 > 0.0f)) {
                        inside = 0;
                    }
                }
            }

            if (inside) {
                ++inside_count;
            } else {
                dst[r * cols + c] = 0.0f;
            }
        }
    }

    return inside_count;
}
