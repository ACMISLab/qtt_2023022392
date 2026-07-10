/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1542
 * Dataset record id: teacher::codenet_371d2262a3a9cb62_variant_b::grounded_direct_v1
 * sample_id: codenet_371d2262a3a9cb62_variant_b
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
int blocked_neighbor_accumulate(int rows, int cols,
                                const int src[rows][cols],
                                int dst[rows][cols],
                                int tile_size)
{
    if (rows <= 0 || cols <= 0 || src == 0 || dst == 0) {
        return -1;
    }
    if (tile_size <= 0) {
        tile_size = 16;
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
                    int sum = src[i][j];

                    if (i > 0) {
                        for (int k = 0; k <= 9; ++k) {
                            if (j < k) {
                                break;
                            }
                            sum += dst[i - 1][j - k];
                        }
                    }

                    if (j > 0) {
                        sum += dst[i][j - 1] / 4;
                    }

                    dst[i][j] = sum;
                }
            }
        }
    }

    int tail_sum = 0;
    for (int j = 0; j < cols; ++j) {
        tail_sum += dst[rows - 1][j];
    }

    return tail_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_neighbor_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int tile_size)
{
    if (rows <= 0 || cols <= 0 || src == 0 || dst == 0) {
        return -1;
    }
    if (tile_size <= 0) {
        tile_size = 16;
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
                int j = bj;

                if (i > 0) {
                    int scalar_end = j_end;
                    if (scalar_end > 9) {
                        scalar_end = 9;
                    }
                    for (; j < scalar_end; ++j) {
                        int sum = src[i][j];
                        for (int k = 0; k <= 9; ++k) {
                            if (j < k) {
                                break;
                            }
                            sum += dst[i - 1][j - k];
                        }
                        dst[i][j] = sum;
                    }

                    int vec_j = j;
                    if (vec_j < 9) {
                        vec_j = 9;
                    }
                    while (vec_j < j_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - vec_j));

                        const int32_t *srcp = (const int32_t *)&src[i][vec_j];
                        const int32_t *p0 = (const int32_t *)&dst[i - 1][vec_j];
                        const int32_t *p1 = (const int32_t *)&dst[i - 1][vec_j - 1];
                        const int32_t *p2 = (const int32_t *)&dst[i - 1][vec_j - 2];
                        const int32_t *p3 = (const int32_t *)&dst[i - 1][vec_j - 3];
                        const int32_t *p4 = (const int32_t *)&dst[i - 1][vec_j - 4];
                        const int32_t *p5 = (const int32_t *)&dst[i - 1][vec_j - 5];
                        const int32_t *p6 = (const int32_t *)&dst[i - 1][vec_j - 6];
                        const int32_t *p7 = (const int32_t *)&dst[i - 1][vec_j - 7];
                        const int32_t *p8 = (const int32_t *)&dst[i - 1][vec_j - 8];
                        const int32_t *p9 = (const int32_t *)&dst[i - 1][vec_j - 9];

                        vint32m1_t vsum = __riscv_vle32_v_i32m1(srcp, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p0, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p1, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p2, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p3, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p4, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p5, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p6, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p7, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p8, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p9, vl), vl);

                        __riscv_vse32_v_i32m1((int32_t *)&dst[i][vec_j], vsum, vl);
                        vec_j += (int)vl;
                    }
                } else {
                    while (j < j_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                        vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)&src[i][j], vl);
                        __riscv_vse32_v_i32m1((int32_t *)&dst[i][j], vsum, vl);
                        j += (int)vl;
                    }
                }

                for (int jj = bj; jj < j_end; ++jj) {
                    if (jj > 0) {
                        dst[i][jj] += dst[i][jj - 1] / 4;
                    }
                }
            }
        }
    }

    int tail_sum = 0;
    {
        size_t remaining = (size_t)cols;
        const int32_t *p = (const int32_t *)&dst[rows - 1][0];

        size_t vlmax = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (remaining >= vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
            p += vlmax;
            remaining -= vlmax;
        }

        if (remaining) {
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            vint32m1_t v = __riscv_vle32_v_i32m1_m(m, p, vlmax);
            v = __riscv_vmerge_vvm_i32m1(vzero, v, m, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        int32_t reduced = 0;
        __riscv_vse32_v_i32m1(&reduced, red, vl1);
        tail_sum = (int)reduced;
    }

    return tail_sum;
}
