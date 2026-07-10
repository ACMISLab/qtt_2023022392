/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1307
 * Dataset record id: teacher::codenet_2e8dcdaf19744153_variant_b::grounded_direct_v1
 * sample_id: codenet_2e8dcdaf19744153_variant_b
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
void tiled_cross_neighborhood_reduce(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int two_factors[rows][cols], int tile_h, int tile_w)
{
    if (rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0 || !src || !dst || !two_factors) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            dst[r][c] = 0;
            two_factors[r][c] = 0;
            c++;
        }
        r++;
    }

    int br = 1;
    while (br < rows - 1) {
        int row_end = br + tile_h;
        if (row_end > rows - 1) {
            row_end = rows - 1;
        }

        int bc = 1;
        while (bc < cols - 1) {
            int col_end = bc + tile_w;
            if (col_end > cols - 1) {
                col_end = cols - 1;
            }

            int rr = br;
            while (rr < row_end) {
                int cc = bc;
                while (cc < col_end) {
                    int sum = src[rr - 1][cc] + src[rr + 1][cc]
                            + src[rr][cc - 1] + src[rr][cc + 1]
                            + (src[rr][cc] * 2);

                    int magnitude = sum;
                    int count = 0;

                    if (magnitude < 0) {
                        magnitude = -magnitude;
                    }

                    while (magnitude != 0 && (magnitude % 2) == 0) {
                        magnitude /= 2;
                        count++;
                    }

                    if (sum < 0) {
                        magnitude = -magnitude;
                    }

                    dst[rr][cc] = magnitude;
                    two_factors[rr][cc] = count;
                    cc++;
                }
                rr++;
            }

            bc += tile_w;
        }

        br += tile_h;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tiled_cross_neighborhood_reduce(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int two_factors[rows][cols], int tile_h, int tile_w)
{
    if (rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0 || !src || !dst || !two_factors) {
        return;
    }

    for (int r = 0; r < rows; r++) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], vz, vl);
            __riscv_vse32_v_i32m1((int32_t *)&two_factors[r][c], vz, vl);
            c += (int)vl;
        }
    }

    int br = 1;
    while (br < rows - 1) {
        int row_end = br + tile_h;
        if (row_end > rows - 1) {
            row_end = rows - 1;
        }

        int bc = 1;
        while (bc < cols - 1) {
            int col_end = bc + tile_w;
            if (col_end > cols - 1) {
                col_end = cols - 1;
            }

            int rr = br;
            while (rr < row_end) {
                int cc = bc;
                while (cc < col_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(col_end - cc));

                    vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)&src[rr - 1][cc], vl);
                    vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)&src[rr + 1][cc], vl);
                    vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)&src[rr][cc - 1], vl);
                    vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)&src[rr][cc + 1], vl);
                    vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)&src[rr][cc], vl);

                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_up, v_down, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);
                    vint32m1_t v_center2 = __riscv_vadd_vv_i32m1(v_center, v_center, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_center2, vl);

                    vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v_sum, 0, vl);
                    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t v_sum_neg = __riscv_vsub_vv_i32m1(v_zero, v_sum, vl);
                    vint32m1_t v_mag = __riscv_vmerge_vvm_i32m1(v_sum, v_sum_neg, m_neg, vl);

                    vint32m1_t v_twos = __riscv_vmv_v_x_i32m1(0, vl);
                    while (1) {
                        vint32m1_t vand1 = __riscv_vand_vx_i32m1(v_mag, 1, vl);
                        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
                        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v_mag, 0, vl);
                        vbool32_t m = __riscv_vmand_mm_b32(m_even, m_nz, vl);
                        if (__riscv_vfirst_m_b32(m, vl) < 0) {
                            break;
                        }

                        vint32m1_t v_shift = __riscv_vsra_vx_i32m1(v_mag, 1, vl);
                        v_mag = __riscv_vmerge_vvm_i32m1(v_mag, v_shift, m, vl);

                        vint32m1_t v_twos_inc = __riscv_vadd_vx_i32m1(v_twos, 1, vl);
                        v_twos = __riscv_vmerge_vvm_i32m1(v_twos, v_twos_inc, m, vl);
                    }

                    vint32m1_t v_mag_neg = __riscv_vsub_vv_i32m1(v_zero, v_mag, vl);
                    v_mag = __riscv_vmerge_vvm_i32m1(v_mag, v_mag_neg, m_neg, vl);

                    __riscv_vse32_v_i32m1((int32_t *)&dst[rr][cc], v_mag, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&two_factors[rr][cc], v_twos, vl);

                    cc += (int)vl;
                }
                rr++;
            }

            bc += tile_w;
        }

        br += tile_h;
    }
}
