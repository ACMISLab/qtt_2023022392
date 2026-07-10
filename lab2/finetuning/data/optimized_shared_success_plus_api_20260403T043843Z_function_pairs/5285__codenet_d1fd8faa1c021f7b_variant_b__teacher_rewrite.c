/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5285
 * Dataset record id: teacher::codenet_d1fd8faa1c021f7b_variant_b::grounded_direct_v1
 * sample_id: codenet_d1fd8faa1c021f7b_variant_b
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
void tiled_neighborhood_reduce(int rows, int cols, const float src[rows][cols], float dst[rows][cols], float row_score[rows]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        row_score[i] = 0.0f;
    }

    const int tile_h = 8;
    const int tile_w = 8;

    for (int bi = 0; bi < rows; bi += tile_h) {
        int i_max = bi + tile_h;
        if (i_max > rows) {
            i_max = rows;
        }

        for (int bj = 0; bj < cols; bj += tile_w) {
            int j_max = bj + tile_w;
            if (j_max > cols) {
                j_max = cols;
            }

            for (int i = bi; i < i_max; ++i) {
                for (int j = bj; j < j_max; ++j) {
                    float acc = 0.0f;
                    int count = 0;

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
                            acc += src[ni][nj];
                            ++count;
                        }
                    }

                    float local = acc / (float)count;
                    float edge_mix = src[i][j];

                    if (j > 0) {
                        edge_mix += 0.5f * src[i][j - 1];
                    }
                    if (j + 1 < cols) {
                        edge_mix += 0.5f * src[i][j + 1];
                    }

                    dst[i][j] = 0.7f * local + 0.3f * edge_mix;
                    row_score[i] += dst[i][j] * dst[i][j];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_neighborhood_reduce(int rows, int cols, const float src[rows][cols], float dst[rows][cols], float row_score[rows])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        row_score[i] = 0.0f;
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            float score = 0.0f;
            for (int j = 0; j < cols; ++j) {
                float acc = 0.0f;
                int count = 0;

                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }
                    const float *srow = src[ni];
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if (nj < 0 || nj >= cols) {
                            continue;
                        }
                        acc += srow[nj];
                        ++count;
                    }
                }

                float local = acc / (float)count;
                float edge_mix = src[i][j];
                if (j > 0) {
                    edge_mix += 0.5f * src[i][j - 1];
                }
                if (j + 1 < cols) {
                    edge_mix += 0.5f * src[i][j + 1];
                }

                float d = 0.7f * local + 0.3f * edge_mix;
                dst[i][j] = d;
                score += d * d;
            }
            row_score[i] = score;
        }
        return;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int i = 0; i < rows; ++i) {
        float score_scalar = 0.0f;
        float *drow = dst[i];

        if (i == 0 || i + 1 == rows) {
            for (int j = 0; j < cols; ++j) {
                float acc = 0.0f;
                int count = 0;

                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }
                    const float *srow = src[ni];
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if (nj < 0 || nj >= cols) {
                            continue;
                        }
                        acc += srow[nj];
                        ++count;
                    }
                }

                float local = acc / (float)count;
                float edge_mix = src[i][j];
                if (j > 0) {
                    edge_mix += 0.5f * src[i][j - 1];
                }
                if (j + 1 < cols) {
                    edge_mix += 0.5f * src[i][j + 1];
                }

                float d = 0.7f * local + 0.3f * edge_mix;
                drow[j] = d;
                score_scalar += d * d;
            }
            row_score[i] = score_scalar;
            continue;
        }

        const float *srowm1 = src[i - 1];
        const float *srow0 = src[i];
        const float *srowp1 = src[i + 1];

        {
            int j = 0;
            float acc = 0.0f;
            int count = 0;

            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const float *srow = src[ni];
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    acc += srow[nj];
                    ++count;
                }
            }

            float local = acc / (float)count;
            float edge_mix = srow0[j];
            if (j + 1 < cols) {
                edge_mix += 0.5f * srow0[j + 1];
            }

            float d = 0.7f * local + 0.3f * edge_mix;
            drow[j] = d;
            score_scalar += d * d;
        }

        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int j = 1;
        const int interior_end = cols - 1;
        const int step = (int)vlmax;

        if (step > 0) {
            for (; j + step <= interior_end; j += step) {
                const size_t vl = vlmax;

                vfloat32m1_t v00 = __riscv_vle32_v_f32m1(srowm1 + (j - 1), vl);
                vfloat32m1_t v01 = __riscv_vle32_v_f32m1(srowm1 + j, vl);
                vfloat32m1_t v02 = __riscv_vle32_v_f32m1(srowm1 + (j + 1), vl);

                vfloat32m1_t v10 = __riscv_vle32_v_f32m1(srow0 + (j - 1), vl);
                vfloat32m1_t v11 = __riscv_vle32_v_f32m1(srow0 + j, vl);
                vfloat32m1_t v12 = __riscv_vle32_v_f32m1(srow0 + (j + 1), vl);

                vfloat32m1_t v20 = __riscv_vle32_v_f32m1(srowp1 + (j - 1), vl);
                vfloat32m1_t v21 = __riscv_vle32_v_f32m1(srowp1 + j, vl);
                vfloat32m1_t v22 = __riscv_vle32_v_f32m1(srowp1 + (j + 1), vl);

                vfloat32m1_t vacc = __riscv_vfadd_vv_f32m1(v00, v01, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v02, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v10, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v11, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v12, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v20, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v21, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, v22, vl);

                vfloat32m1_t vlocal = __riscv_vfdiv_vf_f32m1(vacc, 9.0f, vl);

                vfloat32m1_t vedge = __riscv_vfadd_vv_f32m1(v10, v12, vl);
                vedge = __riscv_vfmul_vf_f32m1(vedge, 0.5f, vl);
                vedge = __riscv_vfadd_vv_f32m1(vedge, v11, vl);

                vfloat32m1_t vdst = __riscv_vfmul_vf_f32m1(vlocal, 0.7f, vl);
                vfloat32m1_t vtmp = __riscv_vfmul_vf_f32m1(vedge, 0.3f, vl);
                vdst = __riscv_vfadd_vv_f32m1(vdst, vtmp, vl);

                __riscv_vse32_v_f32m1(drow + j, vdst, vl);

                vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdst, vdst, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vsq, vl);
            }
        }

        for (; j < interior_end; ++j) {
            float acc = srowm1[j - 1] + srowm1[j] + srowm1[j + 1] + srow0[j - 1] + srow0[j] + srow0[j + 1] +
                        srowp1[j - 1] + srowp1[j] + srowp1[j + 1];
            float local = acc / 9.0f;
            float edge_mix = srow0[j] + 0.5f * (srow0[j - 1] + srow0[j + 1]);
            float d = 0.7f * local + 0.3f * edge_mix;
            drow[j] = d;
            score_scalar += d * d;
        }

        {
            int j_last = cols - 1;
            float acc = 0.0f;
            int count = 0;

            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const float *srow = src[ni];
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j_last + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    acc += srow[nj];
                    ++count;
                }
            }

            float local = acc / (float)count;
            float edge_mix = srow0[j_last];
            edge_mix += 0.5f * srow0[j_last - 1];

            float d = 0.7f * local + 0.3f * edge_mix;
            drow[j_last] = d;
            score_scalar += d * d;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
        score_scalar += __riscv_vfmv_f_s_f32m1_f32(vred);

        row_score[i] = score_scalar;
    }
}
