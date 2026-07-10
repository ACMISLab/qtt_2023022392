/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6017
 * Dataset record id: teacher::codenet_2ef1cce5c9961c0c_variant_b::whitelist_strict_v1
 * sample_id: codenet_2ef1cce5c9961c0c_variant_b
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
void tiled_neighbor_blur(const float *src, float *dst, int rows, int cols, int tile_size) {
    if (!src || !dst || rows <= 0 || cols <= 0 || tile_size <= 0) {
        return;
    }

    for (int bi = 0; bi < rows; bi += tile_size) {
        int i_end = bi + tile_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += tile_size) {
            int j_end = bj + tile_size;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    float acc = 0.0f;
                    int wsum = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }

                            int w = (di == 0 && dj == 0) ? 4 : ((di == 0 || dj == 0) ? 2 : 1);
                            acc += src[ni * cols + nj] * (float)w;
                            wsum += w;
                        }
                    }

                    dst[i * cols + j] = acc / (float)wsum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighbor_blur(const float *src, float *dst, int rows, int cols, int tile_size) {
    if (!src || !dst || rows <= 0 || cols <= 0 || tile_size <= 0) {
        return;
    }

    for (int bi = 0; bi < rows; bi += tile_size) {
        int i_end = bi + tile_size;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += tile_size) {
            int j_end = bj + tile_size;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                if (rows < 3 || cols < 3 || i == 0 || i == rows - 1) {
                    for (int j = bj; j < j_end; ++j) {
                        float acc = 0.0f;
                        int wsum = 0;

                        for (int di = -1; di <= 1; ++di) {
                            int ni = i + di;
                            if (ni < 0 || ni >= rows) {
                                continue;
                            }

                            for (int dj = -1; dj <= 1; ++dj) {
                                int nj = j + dj;
                                if (nj < 0 || nj >= cols) {
                                    continue;
                                }

                                int w = (di == 0 && dj == 0) ? 4 : ((di == 0 || dj == 0) ? 2 : 1);
                                acc += src[ni * cols + nj] * (float)w;
                                wsum += w;
                            }
                        }

                        dst[i * cols + j] = acc / (float)wsum;
                    }
                    continue;
                }

                const float *rowm1 = src + (i - 1) * cols;
                const float *row0 = src + i * cols;
                const float *rowp1 = src + (i + 1) * cols;
                float *outrow = dst + i * cols;

                int j_vec_start = bj;
                if (j_vec_start < 1) {
                    j_vec_start = 1;
                }
                int j_vec_end = j_end;
                if (j_vec_end > cols - 1) {
                    j_vec_end = cols - 1;
                }

                for (int j = bj; j < j_vec_start; ++j) {
                    float acc = 0.0f;
                    int wsum = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }

                            int w = (di == 0 && dj == 0) ? 4 : ((di == 0 || dj == 0) ? 2 : 1);
                            acc += src[ni * cols + nj] * (float)w;
                            wsum += w;
                        }
                    }

                    outrow[j] = acc / (float)wsum;
                }

                int j = j_vec_start;
                while (j < j_vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(j_vec_end - j));

                    vfloat32m1_t top_l = __riscv_vle32_v_f32m1(rowm1 + (j - 1), vl);
                    vfloat32m1_t top_c = __riscv_vle32_v_f32m1(rowm1 + j, vl);
                    vfloat32m1_t top_r = __riscv_vle32_v_f32m1(rowm1 + (j + 1), vl);

                    vfloat32m1_t mid_l = __riscv_vle32_v_f32m1(row0 + (j - 1), vl);
                    vfloat32m1_t mid_c = __riscv_vle32_v_f32m1(row0 + j, vl);
                    vfloat32m1_t mid_r = __riscv_vle32_v_f32m1(row0 + (j + 1), vl);

                    vfloat32m1_t bot_l = __riscv_vle32_v_f32m1(rowp1 + (j - 1), vl);
                    vfloat32m1_t bot_c = __riscv_vle32_v_f32m1(rowp1 + j, vl);
                    vfloat32m1_t bot_r = __riscv_vle32_v_f32m1(rowp1 + (j + 1), vl);

                    vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0f, vl);

                    acc = __riscv_vfadd_vv_f32m1(acc, top_l, vl);
                    vfloat32m1_t tmp = __riscv_vfmul_vf_f32m1(top_c, 2.0f, vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, tmp, vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, top_r, vl);

                    tmp = __riscv_vfmul_vf_f32m1(mid_l, 2.0f, vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, tmp, vl);
                    tmp = __riscv_vfmul_vf_f32m1(mid_c, 4.0f, vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, tmp, vl);
                    tmp = __riscv_vfmul_vf_f32m1(mid_r, 2.0f, vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, tmp, vl);

                    acc = __riscv_vfadd_vv_f32m1(acc, bot_l, vl);
                    tmp = __riscv_vfmul_vf_f32m1(bot_c, 2.0f, vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, tmp, vl);
                    acc = __riscv_vfadd_vv_f32m1(acc, bot_r, vl);

                    vfloat32m1_t outv = __riscv_vfmul_vf_f32m1(acc, 0.0625f, vl);
                    __riscv_vse32_v_f32m1(outrow + j, outv, vl);

                    j += (int)vl;
                }

                for (int jj = j_vec_end; jj < j_end; ++jj) {
                    float acc = 0.0f;
                    int wsum = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }

                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = jj + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }

                            int w = (di == 0 && dj == 0) ? 4 : ((di == 0 || dj == 0) ? 2 : 1);
                            acc += src[ni * cols + nj] * (float)w;
                            wsum += w;
                        }
                    }

                    outrow[jj] = acc / (float)wsum;
                }
            }
        }
    }
}
