/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2173
 * Dataset record id: teacher::codenet_4ed7da9c581f85e8_variant_b::grounded_direct_v1
 * sample_id: codenet_4ed7da9c581f85e8_variant_b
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
int triangle_block_smooth(
    int rows,
    int cols,
    const double triangle[3][2],
    const double center[2],
    const double src[rows][cols],
    double dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    double edge[3][2];
    double vertex_from_center[3][2];
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        edge[i][0] = triangle[j][0] - triangle[i][0];
        edge[i][1] = triangle[j][1] - triangle[i][1];
        vertex_from_center[i][0] = triangle[i][0] - center[0];
        vertex_from_center[i][1] = triangle[i][1] - center[1];
    }

    int updated = 0;
    const int block = 4;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }
        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    double ray_x = (double)c - center[0];
                    double ray_y = (double)r - center[1];

                    int intersects = 0;
                    for (int i = 0; i < 3; ++i) {
                        double denom = edge[i][0] * ray_y - ray_x * edge[i][1];
                        if (denom > -1e-12 && denom < 1e-12) {
                            continue;
                        }

                        double t = (edge[i][0] * vertex_from_center[i][1] -
                                    vertex_from_center[i][0] * edge[i][1]) / denom;
                        double u = (ray_x * vertex_from_center[i][1] -
                                    vertex_from_center[i][0] * ray_y) / denom;

                        if (t > 0.0 && t <= 1.0 && u > 0.0 && u <= 1.0) {
                            intersects = 1;
                            break;
                        }
                    }

                    if (!intersects) {
                        double sum = 0.0;
                        int count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                sum += src[rr][cc];
                                ++count;
                            }
                        }
                        dst[r][c] = sum / (double)count;
                        ++updated;
                    } else {
                        dst[r][c] = src[r][c];
                    }
                }
            }
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int triangle_block_smooth(int rows, int cols, const double triangle[3][2], const double center[2], const double src[rows][cols], double dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    double edge[3][2];
    double vertex_from_center[3][2];
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        edge[i][0] = triangle[j][0] - triangle[i][0];
        edge[i][1] = triangle[j][1] - triangle[i][1];
        vertex_from_center[i][0] = triangle[i][0] - center[0];
        vertex_from_center[i][1] = triangle[i][1] - center[1];
    }

    int updated = 0;
    const int can_vec = (rows > 2 && cols > 2);
    const double cx = center[0];
    const double cy = center[1];

    for (int r = 0; r < rows; ++r) {
        if (can_vec && r > 0 && r < rows - 1) {
            const double *row_prev = src[r - 1];
            const double *row_cur = src[r];
            const double *row_next = src[r + 1];

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)((cols - 1) - c));

                vfloat64m1_t p0 = __riscv_vle64_v_f64m1(&row_prev[c - 1], vl);
                vfloat64m1_t p1 = __riscv_vle64_v_f64m1(&row_prev[c], vl);
                vfloat64m1_t p2 = __riscv_vle64_v_f64m1(&row_prev[c + 1], vl);

                vfloat64m1_t q0 = __riscv_vle64_v_f64m1(&row_cur[c - 1], vl);
                vfloat64m1_t q1 = __riscv_vle64_v_f64m1(&row_cur[c], vl);
                vfloat64m1_t q2 = __riscv_vle64_v_f64m1(&row_cur[c + 1], vl);

                vfloat64m1_t n0 = __riscv_vle64_v_f64m1(&row_next[c - 1], vl);
                vfloat64m1_t n1 = __riscv_vle64_v_f64m1(&row_next[c], vl);
                vfloat64m1_t n2 = __riscv_vle64_v_f64m1(&row_next[c + 1], vl);

                vfloat64m1_t s = __riscv_vfadd_vv_f64m1(p0, p1, vl);
                s = __riscv_vfadd_vv_f64m1(s, p2, vl);
                s = __riscv_vfadd_vv_f64m1(s, q0, vl);
                s = __riscv_vfadd_vv_f64m1(s, q1, vl);
                s = __riscv_vfadd_vv_f64m1(s, q2, vl);
                s = __riscv_vfadd_vv_f64m1(s, n0, vl);
                s = __riscv_vfadd_vv_f64m1(s, n1, vl);
                s = __riscv_vfadd_vv_f64m1(s, n2, vl);

                s = __riscv_vfdiv_vf_f64m1(s, 9.0, vl);
                __riscv_vse64_v_f64m1(&dst[r][c], s, vl);

                c += (int)vl;
            }
        }

        for (int c = 0; c < cols; ++c) {
            double ray_x = (double)c - cx;
            double ray_y = (double)r - cy;

            int intersects = 0;
            for (int i = 0; i < 3; ++i) {
                double denom = edge[i][0] * ray_y - ray_x * edge[i][1];
                if (denom > -1e-12 && denom < 1e-12) {
                    continue;
                }

                double t = (edge[i][0] * vertex_from_center[i][1] -
                            vertex_from_center[i][0] * edge[i][1]) / denom;
                double u = (ray_x * vertex_from_center[i][1] -
                            vertex_from_center[i][0] * ray_y) / denom;

                if (t > 0.0 && t <= 1.0 && u > 0.0 && u <= 1.0) {
                    intersects = 1;
                    break;
                }
            }

            if (!intersects) {
                if (!(can_vec && r > 0 && r < rows - 1 && c > 0 && c < cols - 1)) {
                    double sum = 0.0;
                    int count = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr][cc];
                            ++count;
                        }
                    }
                    dst[r][c] = sum / (double)count;
                }
                ++updated;
            } else {
                dst[r][c] = src[r][c];
            }
        }
    }

    return updated;
}
