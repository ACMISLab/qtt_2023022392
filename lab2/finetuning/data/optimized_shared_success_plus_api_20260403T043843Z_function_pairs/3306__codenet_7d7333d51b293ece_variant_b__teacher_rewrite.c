/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3306
 * Dataset record id: teacher::codenet_7d7333d51b293ece_variant_b::grounded_direct_v1
 * sample_id: codenet_7d7333d51b293ece_variant_b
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
void neighborhood_block_average(const float *input, float *output, int rows, int cols, int stride, int block_size) {
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || stride < cols || block_size <= 0) {
        return;
    }

    for (int bi = 0; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    float sum = 0.0f;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        const float *row_ptr = input + ni * stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }

                    output[i * stride + j] = sum / (float)count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_block_average(const float *input, float *output, int rows, int cols, int stride, int block_size)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || stride < cols || block_size <= 0) {
        return;
    }

    const float inv9 = 1.0f / 9.0f;

    for (int bi = 0; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                float *out_row = output + (int64_t)i * stride;

                if (i <= 0 || i >= rows - 1) {
                    for (int j = bj; j < j_end; ++j) {
                        float sum = 0.0f;
                        int count = 0;

                        for (int di = -1; di <= 1; ++di) {
                            int ni = i + di;
                            if (ni < 0 || ni >= rows) {
                                continue;
                            }
                            const float *row_ptr = input + (int64_t)ni * stride;
                            for (int dj = -1; dj <= 1; ++dj) {
                                int nj = j + dj;
                                if (nj < 0 || nj >= cols) {
                                    continue;
                                }
                                sum += row_ptr[nj];
                                ++count;
                            }
                        }

                        out_row[j] = sum / (float)count;
                    }
                    continue;
                }

                int vec_begin = bj < 1 ? 1 : bj;
                int vec_end = j_end > (cols - 1) ? (cols - 1) : j_end;

                for (int j = bj; j < vec_begin; ++j) {
                    float sum = 0.0f;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        const float *row_ptr = input + (int64_t)ni * stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }

                    out_row[j] = sum / (float)count;
                }

                if (vec_begin < vec_end) {
                    const float *row_m1 = input + (int64_t)(i - 1) * stride;
                    const float *row_0 = input + (int64_t)i * stride;
                    const float *row_p1 = input + (int64_t)(i + 1) * stride;

                    int j = vec_begin;
                    while (j < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - j));

                        vfloat32m1_t a0 = __riscv_vle32_v_f32m1(row_m1 + (j - 1), vl);
                        vfloat32m1_t a1 = __riscv_vle32_v_f32m1(row_m1 + j, vl);
                        vfloat32m1_t a2 = __riscv_vle32_v_f32m1(row_m1 + (j + 1), vl);

                        vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row_0 + (j - 1), vl);
                        vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row_0 + j, vl);
                        vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row_0 + (j + 1), vl);

                        vfloat32m1_t c0 = __riscv_vle32_v_f32m1(row_p1 + (j - 1), vl);
                        vfloat32m1_t c1 = __riscv_vle32_v_f32m1(row_p1 + j, vl);
                        vfloat32m1_t c2 = __riscv_vle32_v_f32m1(row_p1 + (j + 1), vl);

                        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a0, a1, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, a2, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, c0, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, c1, vl);
                        sum = __riscv_vfadd_vv_f32m1(sum, c2, vl);

                        vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
                        __riscv_vse32_v_f32m1(out_row + j, avg, vl);

                        j += (int)vl;
                    }
                }

                for (int j = vec_end; j < j_end; ++j) {
                    float sum = 0.0f;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        const float *row_ptr = input + (int64_t)ni * stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_ptr[nj];
                            ++count;
                        }
                    }

                    out_row[j] = sum / (float)count;
                }
            }
        }
    }
}
