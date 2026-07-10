/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1144
 * Dataset record id: teacher::codenet_28a0fb9d3c9c794d_variant_b::grounded_direct_v1
 * sample_id: codenet_28a0fb9d3c9c794d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void block_weighted_smooth_2d(const float *input, float *output, int rows, int cols, int block_size) {
    if (!input || !output || rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    for (int by = 0; by < rows; by += block_size) {
        int y_end = by + block_size;
        if (y_end > rows) y_end = rows;

        for (int bx = 0; bx < cols; bx += block_size) {
            int x_end = bx + block_size;
            if (x_end > cols) x_end = cols;

            for (int y = by; y < y_end; ++y) {
                for (int x = bx; x < x_end; ++x) {
                    float sum = 0.0f;
                    float weight_sum = 0.0f;

                    for (int dy = -1; dy <= 1; ++dy) {
                        int yy = y + dy;
                        if (yy < 0 || yy >= rows) continue;

                        for (int dx = -1; dx <= 1; ++dx) {
                            int xx = x + dx;
                            if (xx < 0 || xx >= cols) continue;

                            float w;
                            if (dy == 0 && dx == 0) {
                                w = 4.0f;
                            } else if (dy == 0 || dx == 0) {
                                w = 2.0f;
                            } else {
                                w = 1.0f;
                            }

                            sum += input[yy * cols + xx] * w;
                            weight_sum += w;
                        }
                    }

                    output[y * cols + x] = sum / (weight_sum > 0.0f ? weight_sum : 1.0f);
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_weighted_smooth_2d(const float *input, float *output, int rows, int cols, int block_size)
{
    if (!input || !output || rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    if (input == output) {
        for (int by = 0; by < rows; by += block_size) {
            int y_end = by + block_size;
            if (y_end > rows) {
                y_end = rows;
            }

            for (int bx = 0; bx < cols; bx += block_size) {
                int x_end = bx + block_size;
                if (x_end > cols) {
                    x_end = cols;
                }

                for (int y = by; y < y_end; ++y) {
                    for (int x = bx; x < x_end; ++x) {
                        float sum = 0.0f;
                        float weight_sum = 0.0f;

                        for (int dy = -1; dy <= 1; ++dy) {
                            int yy = y + dy;
                            if (yy < 0 || yy >= rows) {
                                continue;
                            }

                            for (int dx = -1; dx <= 1; ++dx) {
                                int xx = x + dx;
                                if (xx < 0 || xx >= cols) {
                                    continue;
                                }

                                float w;
                                if (dy == 0 && dx == 0) {
                                    w = 4.0f;
                                } else if (dy == 0 || dx == 0) {
                                    w = 2.0f;
                                } else {
                                    w = 1.0f;
                                }

                                sum += input[yy * cols + xx] * w;
                                weight_sum += w;
                            }
                        }

                        output[y * cols + x] = sum / (weight_sum > 0.0f ? weight_sum : 1.0f);
                    }
                }
            }
        }
        return;
    }

    for (int by = 0; by < rows; by += block_size) {
        int y_end = by + block_size;
        if (y_end > rows) {
            y_end = rows;
        }

        for (int bx = 0; bx < cols; bx += block_size) {
            int x_end = bx + block_size;
            if (x_end > cols) {
                x_end = cols;
            }

            for (int y = by; y < y_end; ++y) {
                int x = bx;
                int vec_begin = x_end;
                int vec_end = x_end;
                const int interior = (y > 0) && (y < rows - 1);

                if (interior) {
                    vec_begin = (bx > 1) ? bx : 1;
                    vec_end = (x_end < (cols - 1)) ? x_end : (cols - 1);
                }

                for (; x < vec_begin; ++x) {
                    float sum = 0.0f;
                    float weight_sum = 0.0f;

                    for (int dy = -1; dy <= 1; ++dy) {
                        int yy = y + dy;
                        if (yy < 0 || yy >= rows) {
                            continue;
                        }

                        for (int dx = -1; dx <= 1; ++dx) {
                            int xx = x + dx;
                            if (xx < 0 || xx >= cols) {
                                continue;
                            }

                            float w;
                            if (dy == 0 && dx == 0) {
                                w = 4.0f;
                            } else if (dy == 0 || dx == 0) {
                                w = 2.0f;
                            } else {
                                w = 1.0f;
                            }

                            sum += input[yy * cols + xx] * w;
                            weight_sum += w;
                        }
                    }

                    output[y * cols + x] = sum / (weight_sum > 0.0f ? weight_sum : 1.0f);
                }

                if (interior) {
                    const float *row_up = input + (y - 1) * cols;
                    const float *row_mid = input + y * cols;
                    const float *row_down = input + (y + 1) * cols;
                    float *out_row = output + y * cols;

                    while (x < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - x));

                        vfloat32m1_t v_ul = __riscv_vle32_v_f32m1(row_up + x - 1, vl);
                        vfloat32m1_t v_up = __riscv_vle32_v_f32m1(row_up + x, vl);
                        vfloat32m1_t v_ur = __riscv_vle32_v_f32m1(row_up + x + 1, vl);
                        vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row_mid + x - 1, vl);
                        vfloat32m1_t v_center = __riscv_vle32_v_f32m1(row_mid + x, vl);
                        vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row_mid + x + 1, vl);
                        vfloat32m1_t v_dl = __riscv_vle32_v_f32m1(row_down + x - 1, vl);
                        vfloat32m1_t v_down = __riscv_vle32_v_f32m1(row_down + x, vl);
                        vfloat32m1_t v_dr = __riscv_vle32_v_f32m1(row_down + x + 1, vl);

                        vfloat32m1_t vsum = v_ul;
                        vsum = __riscv_vfmacc_vf_f32m1(vsum, 2.0f, v_up, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, v_ur, vl);
                        vsum = __riscv_vfmacc_vf_f32m1(vsum, 2.0f, v_left, vl);
                        vsum = __riscv_vfmacc_vf_f32m1(vsum, 4.0f, v_center, vl);
                        vsum = __riscv_vfmacc_vf_f32m1(vsum, 2.0f, v_right, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, v_dl, vl);
                        vsum = __riscv_vfmacc_vf_f32m1(vsum, 2.0f, v_down, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, v_dr, vl);
                        vsum = __riscv_vfmul_vf_f32m1(vsum, 0.0625f, vl);

                        __riscv_vse32_v_f32m1(out_row + x, vsum, vl);
                        x += (int)vl;
                    }
                }

                for (; x < x_end; ++x) {
                    float sum = 0.0f;
                    float weight_sum = 0.0f;

                    for (int dy = -1; dy <= 1; ++dy) {
                        int yy = y + dy;
                        if (yy < 0 || yy >= rows) {
                            continue;
                        }

                        for (int dx = -1; dx <= 1; ++dx) {
                            int xx = x + dx;
                            if (xx < 0 || xx >= cols) {
                                continue;
                            }

                            float w;
                            if (dy == 0 && dx == 0) {
                                w = 4.0f;
                            } else if (dy == 0 || dx == 0) {
                                w = 2.0f;
                            } else {
                                w = 1.0f;
                            }

                            sum += input[yy * cols + xx] * w;
                            weight_sum += w;
                        }
                    }

                    output[y * cols + x] = sum / (weight_sum > 0.0f ? weight_sum : 1.0f);
                }
            }
        }
    }
}
