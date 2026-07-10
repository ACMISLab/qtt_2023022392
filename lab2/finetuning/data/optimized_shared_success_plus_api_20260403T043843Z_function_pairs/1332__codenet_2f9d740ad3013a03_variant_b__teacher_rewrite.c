/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1332
 * Dataset record id: teacher::codenet_2f9d740ad3013a03_variant_b::grounded_direct_v1
 * sample_id: codenet_2f9d740ad3013a03_variant_b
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
void blockwise_neighbor_blend(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int block_size) {
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || block_size <= 0) {
        return;
    }

    for (int bi = 0; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) i_end = rows;

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) j_end = cols;

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    float sum = 0.0f;
                    int cnt = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) continue;

                        const float *row_ptr = src + ni * src_stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) continue;
                            sum += row_ptr[nj];
                            ++cnt;
                        }
                    }

                    float center = src[i * src_stride + j];
                    float local_avg = (cnt > 0) ? (sum / (float)cnt) : 0.0f;
                    dst[i * dst_stride + j] = 0.6f * center + 0.4f * local_avg;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blockwise_neighbor_blend(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride, int block_size)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols || block_size <= 0) {
        return;
    }

    for (int bi = 0; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) i_end = rows;

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) j_end = cols;

            for (int i = bi; i < i_end; ++i) {
                float *dst_row = dst + i * dst_stride;

                if (rows < 3 || cols < 3 || i == 0 || i == rows - 1) {
                    for (int j = bj; j < j_end; ++j) {
                        float sum = 0.0f;
                        int cnt = 0;

                        for (int di = -1; di <= 1; ++di) {
                            int ni = i + di;
                            if (ni < 0 || ni >= rows) continue;

                            const float *row_ptr = src + ni * src_stride;
                            for (int dj = -1; dj <= 1; ++dj) {
                                int nj = j + dj;
                                if (nj < 0 || nj >= cols) continue;
                                sum += row_ptr[nj];
                                ++cnt;
                            }
                        }

                        float center = src[i * src_stride + j];
                        float local_avg = (cnt > 0) ? (sum / (float)cnt) : 0.0f;
                        dst_row[j] = 0.6f * center + 0.4f * local_avg;
                    }
                    continue;
                }

                int vec_start = bj;
                if (vec_start < 1) vec_start = 1;
                int vec_end = j_end;
                if (vec_end > cols - 1) vec_end = cols - 1;

                for (int j = bj; j < vec_start; ++j) {
                    float sum = 0.0f;
                    int cnt = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) continue;

                        const float *row_ptr = src + ni * src_stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) continue;
                            sum += row_ptr[nj];
                            ++cnt;
                        }
                    }

                    float center = src[i * src_stride + j];
                    float local_avg = (cnt > 0) ? (sum / (float)cnt) : 0.0f;
                    dst_row[j] = 0.6f * center + 0.4f * local_avg;
                }

                const float *rowm1 = src + (i - 1) * src_stride;
                const float *row0  = src + i * src_stride;
                const float *rowp1 = src + (i + 1) * src_stride;

                int j = vec_start;
                while (j < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - j));

                    vfloat32m1_t a0 = __riscv_vle32_v_f32m1(rowm1 + (j - 1), vl);
                    vfloat32m1_t a1 = __riscv_vle32_v_f32m1(rowm1 + (j + 0), vl);
                    vfloat32m1_t a2 = __riscv_vle32_v_f32m1(rowm1 + (j + 1), vl);

                    vfloat32m1_t b0 = __riscv_vle32_v_f32m1(row0 + (j - 1), vl);
                    vfloat32m1_t b1 = __riscv_vle32_v_f32m1(row0 + (j + 0), vl);
                    vfloat32m1_t b2 = __riscv_vle32_v_f32m1(row0 + (j + 1), vl);

                    vfloat32m1_t c0 = __riscv_vle32_v_f32m1(rowp1 + (j - 1), vl);
                    vfloat32m1_t c1 = __riscv_vle32_v_f32m1(rowp1 + (j + 0), vl);
                    vfloat32m1_t c2 = __riscv_vle32_v_f32m1(rowp1 + (j + 1), vl);

                    vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a0, a1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, a2, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, b2, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, c0, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, c1, vl);
                    sum = __riscv_vfadd_vv_f32m1(sum, c2, vl);

                    vfloat32m1_t local_avg = __riscv_vfmul_vf_f32m1(sum, 0.1111111119f, vl);
                    vfloat32m1_t center = b1;

                    vfloat32m1_t out = __riscv_vfmul_vf_f32m1(center, 0.6f, vl);
                    out = __riscv_vfmacc_vf_f32m1(out, 0.4f, local_avg, vl);

                    __riscv_vse32_v_f32m1(dst_row + j, out, vl);
                    j += (int)vl;
                }

                for (int jj = vec_end; jj < j_end; ++jj) {
                    float sum = 0.0f;
                    int cnt = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) continue;

                        const float *row_ptr = src + ni * src_stride;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = jj + dj;
                            if (nj < 0 || nj >= cols) continue;
                            sum += row_ptr[nj];
                            ++cnt;
                        }
                    }

                    float center = src[i * src_stride + jj];
                    float local_avg = (cnt > 0) ? (sum / (float)cnt) : 0.0f;
                    dst_row[jj] = 0.6f * center + 0.4f * local_avg;
                }
            }
        }
    }
}
