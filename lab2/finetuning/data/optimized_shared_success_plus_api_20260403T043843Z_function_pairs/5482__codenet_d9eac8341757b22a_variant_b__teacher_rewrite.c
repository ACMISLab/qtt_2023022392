/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5482
 * Dataset record id: teacher::codenet_d9eac8341757b22a_variant_b::grounded_direct_v1
 * sample_id: codenet_d9eac8341757b22a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void smooth_symmetric_tiles(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int tile)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 16;
    }

    for (int ii = 0; ii < rows; ii += tile) {
        int i_end = ii + tile;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int jj = 0; jj < cols; jj += tile) {
            int j_end = jj + tile;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = ii; i < i_end; ++i) {
                for (int j = jj; j < j_end; ++j) {
                    int neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols || (di == 0 && dj == 0)) {
                                continue;
                            }
                            neighbor_sum += src[ni][nj];
                            ++neighbor_count;
                        }
                    }

                    int neighborhood_avg = neighbor_count ? (neighbor_sum / neighbor_count) : src[i][j];
                    int symmetric_mix = src[i][j];
                    if (j < rows && i < cols) {
                        symmetric_mix = (src[i][j] + src[j][i]) / 2;
                    }

                    dst[i][j] = (3 * neighborhood_avg + symmetric_mix) / 4;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_symmetric_tiles(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int tile)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (tile <= 0) {
        tile = 16;
    }

    const long transpose_stride = (long)cols * (long)sizeof(int);

    for (int ii = 0; ii < rows; ii += tile) {
        int i_end = ii + tile;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int jj = 0; jj < cols; jj += tile) {
            int j_end = jj + tile;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = ii; i < i_end; ++i) {
                if (i <= 0 || i >= rows - 1 || cols <= 2) {
                    for (int j = jj; j < j_end; ++j) {
                        int neighbor_sum = 0;
                        int neighbor_count = 0;

                        for (int di = -1; di <= 1; ++di) {
                            int ni = i + di;
                            if (ni < 0 || ni >= rows) {
                                continue;
                            }
                            for (int dj = -1; dj <= 1; ++dj) {
                                int nj = j + dj;
                                if (nj < 0 || nj >= cols || (di == 0 && dj == 0)) {
                                    continue;
                                }
                                neighbor_sum += src[ni][nj];
                                ++neighbor_count;
                            }
                        }

                        int neighborhood_avg = neighbor_count ? (neighbor_sum / neighbor_count) : src[i][j];
                        int symmetric_mix = src[i][j];
                        if (j < rows && i < cols) {
                            symmetric_mix = (src[i][j] + src[j][i]) / 2;
                        }

                        dst[i][j] = (3 * neighborhood_avg + symmetric_mix) / 4;
                    }
                    continue;
                }

                int vec_start = jj;
                if (vec_start < 1) {
                    vec_start = 1;
                }
                int vec_end = j_end;
                if (vec_end > cols - 1) {
                    vec_end = cols - 1;
                }

                for (int j = jj; j < vec_start; ++j) {
                    int neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols || (di == 0 && dj == 0)) {
                                continue;
                            }
                            neighbor_sum += src[ni][nj];
                            ++neighbor_count;
                        }
                    }

                    int neighborhood_avg = neighbor_count ? (neighbor_sum / neighbor_count) : src[i][j];
                    int symmetric_mix = src[i][j];
                    if (j < rows && i < cols) {
                        symmetric_mix = (src[i][j] + src[j][i]) / 2;
                    }

                    dst[i][j] = (3 * neighborhood_avg + symmetric_mix) / 4;
                }

                int j = vec_start;
                if (i < cols) {
                    int transpose_end = vec_end;
                    if (transpose_end > rows) {
                        transpose_end = rows;
                    }

                    while (j < transpose_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(transpose_end - j));

                        vint32m1_t up_left = __riscv_vle32_v_i32m1(&src[i - 1][j - 1], vl);
                        vint32m1_t up_mid = __riscv_vle32_v_i32m1(&src[i - 1][j], vl);
                        vint32m1_t up_right = __riscv_vle32_v_i32m1(&src[i - 1][j + 1], vl);
                        vint32m1_t mid_left = __riscv_vle32_v_i32m1(&src[i][j - 1], vl);
                        vint32m1_t mid_right = __riscv_vle32_v_i32m1(&src[i][j + 1], vl);
                        vint32m1_t down_left = __riscv_vle32_v_i32m1(&src[i + 1][j - 1], vl);
                        vint32m1_t down_mid = __riscv_vle32_v_i32m1(&src[i + 1][j], vl);
                        vint32m1_t down_right = __riscv_vle32_v_i32m1(&src[i + 1][j + 1], vl);

                        vint32m1_t neighbor_sum_vec = __riscv_vadd_vv_i32m1(up_left, up_mid, vl);
                        neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, up_right, vl);
                        neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, mid_left, vl);
                        neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, mid_right, vl);
                        neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, down_left, vl);
                        neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, down_mid, vl);
                        neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, down_right, vl);

                        vint32m1_t neighborhood_avg_vec = __riscv_vdiv_vx_i32m1(neighbor_sum_vec, 8, vl);
                        vint32m1_t center_vec = __riscv_vle32_v_i32m1(&src[i][j], vl);

                        vint32m1_t trans_vec = __riscv_vlse32_v_i32m1(&src[j][i], transpose_stride, vl);
                        vint32m1_t sym_vec =
                            __riscv_vdiv_vx_i32m1(__riscv_vadd_vv_i32m1(center_vec, trans_vec, vl), 2, vl);

                        vint32m1_t out_vec = __riscv_vmul_vx_i32m1(neighborhood_avg_vec, 3, vl);
                        out_vec = __riscv_vadd_vv_i32m1(out_vec, sym_vec, vl);
                        out_vec = __riscv_vdiv_vx_i32m1(out_vec, 4, vl);

                        __riscv_vse32_v_i32m1(&dst[i][j], out_vec, vl);
                        j += (int)vl;
                    }
                }

                while (j < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - j));

                    vint32m1_t up_left = __riscv_vle32_v_i32m1(&src[i - 1][j - 1], vl);
                    vint32m1_t up_mid = __riscv_vle32_v_i32m1(&src[i - 1][j], vl);
                    vint32m1_t up_right = __riscv_vle32_v_i32m1(&src[i - 1][j + 1], vl);
                    vint32m1_t mid_left = __riscv_vle32_v_i32m1(&src[i][j - 1], vl);
                    vint32m1_t mid_right = __riscv_vle32_v_i32m1(&src[i][j + 1], vl);
                    vint32m1_t down_left = __riscv_vle32_v_i32m1(&src[i + 1][j - 1], vl);
                    vint32m1_t down_mid = __riscv_vle32_v_i32m1(&src[i + 1][j], vl);
                    vint32m1_t down_right = __riscv_vle32_v_i32m1(&src[i + 1][j + 1], vl);

                    vint32m1_t neighbor_sum_vec = __riscv_vadd_vv_i32m1(up_left, up_mid, vl);
                    neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, up_right, vl);
                    neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, mid_left, vl);
                    neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, mid_right, vl);
                    neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, down_left, vl);
                    neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, down_mid, vl);
                    neighbor_sum_vec = __riscv_vadd_vv_i32m1(neighbor_sum_vec, down_right, vl);

                    vint32m1_t neighborhood_avg_vec = __riscv_vdiv_vx_i32m1(neighbor_sum_vec, 8, vl);
                    vint32m1_t center_vec = __riscv_vle32_v_i32m1(&src[i][j], vl);

                    vint32m1_t out_vec = __riscv_vmul_vx_i32m1(neighborhood_avg_vec, 3, vl);
                    out_vec = __riscv_vadd_vv_i32m1(out_vec, center_vec, vl);
                    out_vec = __riscv_vdiv_vx_i32m1(out_vec, 4, vl);

                    __riscv_vse32_v_i32m1(&dst[i][j], out_vec, vl);
                    j += (int)vl;
                }

                for (int j_tail = vec_end; j_tail < j_end; ++j_tail) {
                    int neighbor_sum = 0;
                    int neighbor_count = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j_tail + dj;
                            if (nj < 0 || nj >= cols || (di == 0 && dj == 0)) {
                                continue;
                            }
                            neighbor_sum += src[ni][nj];
                            ++neighbor_count;
                        }
                    }

                    int neighborhood_avg = neighbor_count ? (neighbor_sum / neighbor_count) : src[i][j_tail];
                    int symmetric_mix = src[i][j_tail];
                    if (j_tail < rows && i < cols) {
                        symmetric_mix = (src[i][j_tail] + src[j_tail][i]) / 2;
                    }

                    dst[i][j_tail] = (3 * neighborhood_avg + symmetric_mix) / 4;
                }
            }
        }
    }
}
