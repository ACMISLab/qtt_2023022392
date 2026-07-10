/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6256
 * Dataset record id: teacher::codenet_cc86a4f728901425_variant_b::whitelist_strict_v1
 * sample_id: codenet_cc86a4f728901425_variant_b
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
int smooth_inside_polygon_cells(const float *poly_x, const float *poly_y, int vertex_count,
                                const float *input, int rows, int cols, float *output) {
    int inside_cells = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float px = (float)c + 0.5f;
            float py = (float)r + 0.5f;
            int crossings = 0;

            for (int i = 0, j = vertex_count - 1; i < vertex_count; j = i++) {
                float yi = poly_y[i];
                float yj = poly_y[j];
                if ((yi > py) != (yj > py)) {
                    float xi = poly_x[i];
                    float xj = poly_x[j];
                    float x_cross = xj + (py - yj) * (xi - xj) / (yi - yj);
                    if (px <= x_cross) {
                        ++crossings;
                    }
                }
            }

            if (crossings & 1) {
                float sum = 0.0f;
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
                        sum += input[rr * cols + cc];
                        ++count;
                    }
                }

                output[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
                ++inside_cells;
            } else {
                output[r * cols + c] = 0.0f;
            }
        }
    }

    return inside_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_inside_polygon_cells(const float *poly_x, const float *poly_y, int vertex_count,
                                const float *input, int rows, int cols, float *output) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    size_t elem_count;
    if (__builtin_mul_overflow((size_t)rows, (size_t)cols, &elem_count)) {
        elem_count = 0;
    }
    size_t byte_count;
    if (__builtin_mul_overflow(elem_count, sizeof(float), &byte_count)) {
        byte_count = (size_t)-1;
    }

    const uintptr_t in_lo = (uintptr_t)input;
    const uintptr_t out_lo = (uintptr_t)output;
    uintptr_t in_hi, out_hi;
    const int ov_in = __builtin_add_overflow(in_lo, (uintptr_t)byte_count, &in_hi);
    const int ov_out = __builtin_add_overflow(out_lo, (uintptr_t)byte_count, &out_hi);
    const int overlap = ov_in || ov_out || (out_lo < in_hi && in_lo < out_hi);

    int inside_cells = 0;

    if (overlap) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                float px = (float)c + 0.5f;
                float py = (float)r + 0.5f;
                int crossings = 0;

                for (int i = 0, j = vertex_count - 1; i < vertex_count; j = i++) {
                    float yi = poly_y[i];
                    float yj = poly_y[j];
                    if ((yi > py) != (yj > py)) {
                        float xi = poly_x[i];
                        float xj = poly_x[j];
                        float x_cross = xj + (py - yj) * (xi - xj) / (yi - yj);
                        if (px <= x_cross) {
                            ++crossings;
                        }
                    }
                }

                if (crossings & 1) {
                    float sum = 0.0f;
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
                            sum += input[rr * cols + cc];
                            ++count;
                        }
                    }

                    output[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
                    ++inside_cells;
                } else {
                    output[r * cols + c] = 0.0f;
                }
            }
        }

        return inside_cells;
    }

    if (rows > 2 && cols > 2) {
        const float inv9 = 1.0f / 9.0f;
        for (int r = 1; r < rows - 1; ++r) {
            const float *row0 = input + (r - 1) * cols;
            const float *row1 = input + r * cols;
            const float *row2 = input + (r + 1) * cols;
            float *out_row = output + r * cols;
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vfloat32m1_t sum = __riscv_vle32_v_f32m1(row0 + c - 1, vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row0 + c, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row0 + c + 1, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row1 + c - 1, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row1 + c, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row1 + c + 1, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row2 + c - 1, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row2 + c, vl), vl);
                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(row2 + c + 1, vl), vl);

                sum = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
                __riscv_vse32_v_f32m1(out_row + c, sum, vl);
                c += (int)vl;
            }
        }
    }

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                float sum = 0.0f;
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
                        sum += input[rr * cols + cc];
                        ++count;
                    }
                }
                output[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
            }
        }
    } else {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            float sum = 0.0f;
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
                    sum += input[rr * cols + cc];
                    ++count;
                }
            }
            output[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
        }

        r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            float sum = 0.0f;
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
                    sum += input[rr * cols + cc];
                    ++count;
                }
            }
            output[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
        }

        for (r = 1; r < rows - 1; ++r) {
            int c = 0;
            float sum = 0.0f;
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
                    sum += input[rr * cols + cc];
                    ++count;
                }
            }
            output[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;

            c = cols - 1;
            sum = 0.0f;
            count = 0;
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
                    sum += input[rr * cols + cc];
                    ++count;
                }
            }
            output[r * cols + c] = (count > 0) ? (sum / (float)count) : 0.0f;
        }
    }

    for (int r = 0; r < rows; ++r) {
        float py = (float)r + 0.5f;
        for (int c = 0; c < cols; ++c) {
            float px = (float)c + 0.5f;
            int crossings = 0;

            for (int i = 0, j = vertex_count - 1; i < vertex_count; j = i++) {
                float yi = poly_y[i];
                float yj = poly_y[j];
                if ((yi > py) != (yj > py)) {
                    float xi = poly_x[i];
                    float xj = poly_x[j];
                    float x_cross = xj + (py - yj) * (xi - xj) / (yi - yj);
                    if (px <= x_cross) {
                        ++crossings;
                    }
                }
            }

            if (crossings & 1) {
                ++inside_cells;
            } else {
                output[r * cols + c] = 0.0f;
            }
        }
    }

    return inside_cells;
}
