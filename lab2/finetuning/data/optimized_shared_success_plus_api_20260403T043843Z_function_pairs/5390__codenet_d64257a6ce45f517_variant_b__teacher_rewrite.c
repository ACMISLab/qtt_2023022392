/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5390
 * Dataset record id: teacher::codenet_d64257a6ce45f517_variant_b::grounded_direct_v1
 * sample_id: codenet_d64257a6ce45f517_variant_b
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
int block_triangular_filter(const float *input, float *output, int rows, int cols, int radius)
{
    if (!input || !output || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int used_samples = 0;
    const int tile = 8;

    for (int rb = 0; rb < rows; rb += tile) {
        int r_end = rb + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += tile) {
            int c_end = cb + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                for (int c = cb; c < c_end; ++c) {
                    float acc = 0.0f;

                    for (int dr = 0; dr <= radius; ++dr) {
                        int rr = r - dr;
                        if (rr < 0) {
                            break;
                        }

                        int remain = radius - dr;
                        for (int dc = 0; dc <= remain; ++dc) {
                            int cc = c - dc;
                            if (cc < 0) {
                                break;
                            }
                            acc += input[rr * cols + cc];
                            ++used_samples;
                        }
                    }

                    output[r * cols + c] = acc;
                }
            }
        }
    }

    return used_samples;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_triangular_filter(const float *input, float *output, int rows, int cols, int radius)
{
    if (!input || !output || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int used_samples = 0;
    const int tile = 8;

    for (int rb = 0; rb < rows; rb += tile) {
        int r_end = rb + tile;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int cb = 0; cb < cols; cb += tile) {
            int c_end = cb + tile;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = rb; r < r_end; ++r) {
                int dr_max = radius;
                if (dr_max > r) {
                    dr_max = r;
                }
                int per_cell_samples = ((dr_max + 1) * (2 * (radius + 1) - dr_max)) / 2;

                int c_scalar_end = c_end;
                if (c_scalar_end > radius) {
                    c_scalar_end = radius;
                }

                for (int c = cb; c < c_scalar_end; ++c) {
                    float acc = 0.0f;
                    for (int dr = 0; dr <= dr_max; ++dr) {
                        int rr = r - dr;
                        int remain = radius - dr;
                        for (int dc = 0; dc <= remain; ++dc) {
                            int cc = c - dc;
                            if (cc < 0) {
                                break;
                            }
                            acc += input[rr * cols + cc];
                            ++used_samples;
                        }
                    }
                    output[r * cols + c] = acc;
                }

                int c_vec_start = cb;
                if (c_vec_start < radius) {
                    c_vec_start = radius;
                }

                for (int c = c_vec_start; c < c_end;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    const float *row_ptr0 = input + r * cols;

                    vfloat32m1_t vacc = __riscv_vle32_v_f32m1(row_ptr0 + c, vl);

                    for (int dc = 1; dc <= radius; ++dc) {
                        vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr0 + c - dc, vl);
                        vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
                    }

                    for (int dr = 1; dr <= dr_max; ++dr) {
                        int rr = r - dr;
                        int remain = radius - dr;
                        const float *row_ptr = input + rr * cols;
                        for (int dc = 0; dc <= remain; ++dc) {
                            vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr + c - dc, vl);
                            vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
                        }
                    }

                    __riscv_vse32_v_f32m1(output + r * cols + c, vacc, vl);
                    used_samples += per_cell_samples * (int)vl;
                    c += (int)vl;
                }
            }
        }
    }

    return used_samples;
}
