/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1488
 * Dataset record id: teacher::codenet_356f11da8d67921b_variant_b::grounded_direct_v1
 * sample_id: codenet_356f11da8d67921b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
void smooth_cost_grid(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int block_size) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_size <= 0) {
        block_size = 16;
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
                    long long sum = 0;
                    int weight_sum = 0;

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

                            int w = 1;
                            if (di == 0 && dj == 0) {
                                w = 4;
                            } else if (di == 0 || dj == 0) {
                                w = 2;
                            }

                            sum += (long long)src[ni][nj] * w;
                            weight_sum += w;
                        }
                    }

                    int filtered = (int)(sum / weight_sum);
                    if (filtered < 0) {
                        filtered = 0;
                    }
                    dst[i][j] = filtered;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_cost_grid(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int block_size)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (block_size <= 0) {
        block_size = 16;
    }

    for (int bi = 0; bi < rows; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > rows) i_end = rows;

        for (int bj = 0; bj < cols; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > cols) j_end = cols;

            for (int i = bi; i < i_end; ++i) {
                if (i == 0 || i == rows - 1 || cols < 3) {
                    for (int j = bj; j < j_end; ++j) {
                        long long sum = 0;
                        int weight_sum = 0;

                        for (int di = -1; di <= 1; ++di) {
                            int ni = i + di;
                            if (ni < 0 || ni >= rows) continue;

                            for (int dj = -1; dj <= 1; ++dj) {
                                int nj = j + dj;
                                if (nj < 0 || nj >= cols) continue;

                                int w = 1;
                                if (di == 0 && dj == 0) {
                                    w = 4;
                                } else if (di == 0 || dj == 0) {
                                    w = 2;
                                }

                                sum += (long long)src[ni][nj] * w;
                                weight_sum += w;
                            }
                        }

                        int filtered = (int)(sum / weight_sum);
                        if (filtered < 0) filtered = 0;
                        dst[i][j] = filtered;
                    }
                    continue;
                }

                int interior_start = bj;
                if (interior_start < 1) interior_start = 1;
                int interior_end = j_end;
                if (interior_end > cols - 1) interior_end = cols - 1;

                for (int j = bj; j < j_end && j < interior_start; ++j) {
                    long long sum = 0;
                    int weight_sum = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) continue;

                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) continue;

                            int w = 1;
                            if (di == 0 && dj == 0) {
                                w = 4;
                            } else if (di == 0 || dj == 0) {
                                w = 2;
                            }

                            sum += (long long)src[ni][nj] * w;
                            weight_sum += w;
                        }
                    }

                    int filtered = (int)(sum / weight_sum);
                    if (filtered < 0) filtered = 0;
                    dst[i][j] = filtered;
                }

                int j = interior_start;
                while (j < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - j));

                    const int32_t *rowm1 = (const int32_t *)&src[i - 1][0];
                    const int32_t *row0  = (const int32_t *)&src[i][0];
                    const int32_t *rowp1 = (const int32_t *)&src[i + 1][0];

                    vint32m1_t vc32  = __riscv_vle32_v_i32m1(row0 + j, vl);
                    vint32m1_t vup32 = __riscv_vle32_v_i32m1(rowm1 + j, vl);
                    vint32m1_t vdn32 = __riscv_vle32_v_i32m1(rowp1 + j, vl);

                    vint32m1_t vlft32 = __riscv_vle32_v_i32m1(row0 + (j - 1), vl);
                    vint32m1_t vrt32  = __riscv_vle32_v_i32m1(row0 + (j + 1), vl);

                    vint32m1_t vul32 = __riscv_vle32_v_i32m1(rowm1 + (j - 1), vl);
                    vint32m1_t vur32 = __riscv_vle32_v_i32m1(rowm1 + (j + 1), vl);
                    vint32m1_t vdl32 = __riscv_vle32_v_i32m1(rowp1 + (j - 1), vl);
                    vint32m1_t vdr32 = __riscv_vle32_v_i32m1(rowp1 + (j + 1), vl);

                    vint64m2_t vc  = __riscv_vsext_vf2_i64m2(vc32, vl);
                    vint64m2_t vup = __riscv_vsext_vf2_i64m2(vup32, vl);
                    vint64m2_t vdn = __riscv_vsext_vf2_i64m2(vdn32, vl);
                    vint64m2_t vlft = __riscv_vsext_vf2_i64m2(vlft32, vl);
                    vint64m2_t vrt  = __riscv_vsext_vf2_i64m2(vrt32, vl);
                    vint64m2_t vul = __riscv_vsext_vf2_i64m2(vul32, vl);
                    vint64m2_t vur = __riscv_vsext_vf2_i64m2(vur32, vl);
                    vint64m2_t vdl = __riscv_vsext_vf2_i64m2(vdl32, vl);
                    vint64m2_t vdr = __riscv_vsext_vf2_i64m2(vdr32, vl);

                    vint64m2_t vsum = __riscv_vmul_vx_i64m2(vc, 4, vl);

                    vint64m2_t vax = __riscv_vadd_vv_i64m2(vup, vdn, vl);
                    vax = __riscv_vadd_vv_i64m2(vax, vlft, vl);
                    vax = __riscv_vadd_vv_i64m2(vax, vrt, vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vmul_vx_i64m2(vax, 2, vl), vl);

                    vint64m2_t vdg = __riscv_vadd_vv_i64m2(vul, vur, vl);
                    vdg = __riscv_vadd_vv_i64m2(vdg, vdl, vl);
                    vdg = __riscv_vadd_vv_i64m2(vdg, vdr, vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, vdg, vl);

                    vint32m1_t vfiltered = __riscv_vnsra_wx_i32m1(vsum, 4, vl);
                    vfiltered = __riscv_vmax_vx_i32m1(vfiltered, 0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&dst[i][j], vfiltered, vl);

                    j += (int)vl;
                }

                for (int jj = interior_end; jj < j_end; ++jj) {
                    long long sum = 0;
                    int weight_sum = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) continue;

                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = jj + dj;
                            if (nj < 0 || nj >= cols) continue;

                            int w = 1;
                            if (di == 0 && dj == 0) {
                                w = 4;
                            } else if (di == 0 || dj == 0) {
                                w = 2;
                            }

                            sum += (long long)src[ni][nj] * w;
                            weight_sum += w;
                        }
                    }

                    int filtered = (int)(sum / weight_sum);
                    if (filtered < 0) filtered = 0;
                    dst[i][jj] = filtered;
                }
            }
        }
    }
}
