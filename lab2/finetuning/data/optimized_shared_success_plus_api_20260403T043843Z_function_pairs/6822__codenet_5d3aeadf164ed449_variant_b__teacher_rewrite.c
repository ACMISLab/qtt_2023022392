/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6822
 * Dataset record id: teacher::codenet_5d3aeadf164ed449_variant_b::grounded_direct_v1
 * sample_id: codenet_5d3aeadf164ed449_variant_b
 * split: val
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
void blocked_neighborhood_average(int rows, int cols, const float src[rows][cols], float dst[rows][cols]) {
    const int tile = 8;
    for (int bi = 0; bi < rows; bi += tile) {
        int i_end = bi + tile;
        if (i_end > rows) i_end = rows;

        for (int bj = 0; bj < cols; bj += tile) {
            int j_end = bj + tile;
            if (j_end > cols) j_end = cols;

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    float sum = 0.0f;
                    int count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) continue;

                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) continue;
                            sum += src[ni][nj];
                            ++count;
                        }
                    }

                    dst[i][j] = sum / (float)count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighborhood_average(int rows, int cols, const float src[rows][cols], float dst[rows][cols])
{
    const int tile = 8;
    const float inv9 = 1.0f / 9.0f;

    for (int bi = 0; bi < rows; bi += tile) {
        int i_end = bi + tile;
        if (i_end > rows) i_end = rows;

        for (int bj = 0; bj < cols; bj += tile) {
            int j_end = bj + tile;
            if (j_end > cols) j_end = cols;

            for (int i = bi; i < i_end; ++i) {
                if (i <= 0 || i >= rows - 1) {
                    for (int j = bj; j < j_end; ++j) {
                        float sum = 0.0f;
                        int count = 0;
                        for (int di = -1; di <= 1; ++di) {
                            int ni = i + di;
                            if (ni < 0 || ni >= rows) continue;
                            for (int dj = -1; dj <= 1; ++dj) {
                                int nj = j + dj;
                                if (nj < 0 || nj >= cols) continue;
                                sum += src[ni][nj];
                                ++count;
                            }
                        }
                        dst[i][j] = sum / (float)count;
                    }
                    continue;
                }

                int interior_start = bj < 1 ? 1 : bj;
                int interior_end = j_end > (cols - 1) ? (cols - 1) : j_end;
                const float *r0 = src[i - 1];
                const float *r1 = src[i];
                const float *r2 = src[i + 1];
                float *drow = dst[i];

                for (int j = bj; j < interior_start; ++j) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) continue;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) continue;
                            sum += src[ni][nj];
                            ++count;
                        }
                    }
                    dst[i][j] = sum / (float)count;
                }

                int j = interior_start;
                while (j < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - j));

                    vfloat32m1_t a0 = __riscv_vle32_v_f32m1(r0 + (j - 1), vl);
                    vfloat32m1_t a1 = __riscv_vle32_v_f32m1(r0 + j, vl);
                    vfloat32m1_t a2 = __riscv_vle32_v_f32m1(r0 + (j + 1), vl);
                    vfloat32m1_t b0 = __riscv_vle32_v_f32m1(r1 + (j - 1), vl);
                    vfloat32m1_t b1 = __riscv_vle32_v_f32m1(r1 + j, vl);
                    vfloat32m1_t b2 = __riscv_vle32_v_f32m1(r1 + (j + 1), vl);
                    vfloat32m1_t c0 = __riscv_vle32_v_f32m1(r2 + (j - 1), vl);
                    vfloat32m1_t c1 = __riscv_vle32_v_f32m1(r2 + j, vl);
                    vfloat32m1_t c2 = __riscv_vle32_v_f32m1(r2 + (j + 1), vl);

                    vfloat32m1_t s01 = __riscv_vfadd_vv_f32m1(a0, a1, vl);
                    vfloat32m1_t s02 = __riscv_vfadd_vv_f32m1(s01, a2, vl);
                    vfloat32m1_t s11 = __riscv_vfadd_vv_f32m1(b0, b1, vl);
                    vfloat32m1_t s12 = __riscv_vfadd_vv_f32m1(s11, b2, vl);
                    vfloat32m1_t s21 = __riscv_vfadd_vv_f32m1(c0, c1, vl);
                    vfloat32m1_t s22 = __riscv_vfadd_vv_f32m1(s21, c2, vl);
                    vfloat32m1_t srow = __riscv_vfadd_vv_f32m1(s02, s12, vl);
                    vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(srow, s22, vl);

                    vfloat32m1_t avg = __riscv_vfmul_vf_f32m1(sum, inv9, vl);
                    __riscv_vse32_v_f32m1(drow + j, avg, vl);

                    j += (int)vl;
                }

                for (int jj = interior_end; jj < j_end; ++jj) {
                    float sum = 0.0f;
                    int count = 0;
                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) continue;
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = jj + dj;
                            if (nj < 0 || nj >= cols) continue;
                            sum += src[ni][nj];
                            ++count;
                        }
                    }
                    dst[i][jj] = sum / (float)count;
                }
            }
        }
    }
}
