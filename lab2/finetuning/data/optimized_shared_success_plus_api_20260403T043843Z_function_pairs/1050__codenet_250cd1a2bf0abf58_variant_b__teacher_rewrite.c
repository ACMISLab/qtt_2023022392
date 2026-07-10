/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1050
 * Dataset record id: teacher::codenet_250cd1a2bf0abf58_variant_b::grounded_direct_v1
 * sample_id: codenet_250cd1a2bf0abf58_variant_b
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
int score_quadruple_blocks(int rows, int cols,
                           const int grid[rows][cols],
                           int block_h, int block_w,
                           int budget,
                           int out[rows][cols]) {
    int r, c, a, b, d, e;
    int total = 0;
    int area;

    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || budget < 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            out[r][c] = 0;
        }
    }

    area = block_h * block_w;
    if (area <= 0) {
        return 0;
    }

    for (r = 0; r + block_h <= rows; ++r) {
        for (c = 0; c + block_w <= cols; ++c) {
            int block_score = 0;

            for (a = 0; a < area; ++a) {
                if (a > budget) {
                    break;
                }
                for (b = a; b < area; ++b) {
                    if (a + b > budget) {
                        break;
                    }
                    for (d = b; d < area; ++d) {
                        if (a + b + d > budget) {
                            break;
                        }
                        for (e = d; e < area; ++e) {
                            int idx_sum = a + b + d + e;
                            if (idx_sum > budget) {
                                break;
                            }
                            if (idx_sum == budget) {
                                int r0 = r + a / block_w;
                                int c0 = c + a % block_w;
                                int r1 = r + b / block_w;
                                int c1 = c + b % block_w;
                                int r2 = r + d / block_w;
                                int c2 = c + d % block_w;
                                int r3 = r + e / block_w;
                                int c3 = c + e % block_w;
                                int contrast = (grid[r0][c0] + grid[r3][c3]) - (grid[r1][c1] + grid[r2][c2]);

                                if (contrast < 0) {
                                    contrast = -contrast;
                                }
                                block_score += contrast + 1;
                            }
                        }
                    }
                }
            }

            out[r][c] = block_score;
            total += block_score;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_quadruple_blocks(int rows, int cols, const int grid[rows][cols], int block_h, int block_w, int budget, int out[rows][cols])
{
    int r, c, a, b, d, e;
    int total = 0;
    int area;

    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || budget < 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    area = block_h * block_w;
    if (area <= 0) {
        return 0;
    }

    {
        int max_r = rows - block_h + 1;
        int max_c = cols - block_w + 1;

        for (r = 0; r < max_r; ++r) {
            for (a = 0; a < area; ++a) {
                if (a > budget) {
                    break;
                }

                for (b = a; b < area; ++b) {
                    int sum_ab = a + b;
                    if (sum_ab > budget) {
                        break;
                    }

                    for (d = b; d < area; ++d) {
                        int sum_abd = sum_ab + d;
                        if (sum_abd > budget) {
                            break;
                        }

                        for (e = d; e < area; ++e) {
                            int idx_sum = sum_abd + e;
                            if (idx_sum > budget) {
                                break;
                            }
                            if (idx_sum != budget) {
                                continue;
                            }

                            {
                                int r0 = r + a / block_w;
                                int c0 = a % block_w;
                                int r1 = r + b / block_w;
                                int c1 = b % block_w;
                                int r2 = r + d / block_w;
                                int c2 = d % block_w;
                                int r3 = r + e / block_w;
                                int c3 = e % block_w;

                                const int *base0 = &grid[r0][c0];
                                const int *base1 = &grid[r1][c1];
                                const int *base2 = &grid[r2][c2];
                                const int *base3 = &grid[r3][c3];

                                for (c = 0; c < max_c; ) {
                                    size_t vl = __riscv_vsetvl_e32m1((size_t)(max_c - c));
                                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(base0 + c), vl);
                                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(base1 + c), vl);
                                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(base2 + c), vl);
                                    vint32m1_t v3 = __riscv_vle32_v_i32m1((const int32_t *)(base3 + c), vl);

                                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(v0, v3, vl);
                                    vint32m1_t vdiff = __riscv_vsub_vv_i32m1(__riscv_vsub_vv_i32m1(vsum, v1, vl), v2, vl);

                                    vint32m1_t sign = __riscv_vsra_vx_i32m1(vdiff, 31, vl);
                                    vint32m1_t x = __riscv_vxor_vv_i32m1(vdiff, sign, vl);
                                    vint32m1_t vabs = __riscv_vsub_vv_i32m1(x, sign, vl);
                                    vint32m1_t vadd = __riscv_vadd_vx_i32m1(vabs, 1, vl);

                                    vint32m1_t vout = __riscv_vle32_v_i32m1((const int32_t *)&out[r][c], vl);
                                    vint32m1_t vnew = __riscv_vadd_vv_i32m1(vout, vadd, vl);
                                    __riscv_vse32_v_i32m1((int32_t *)&out[r][c], vnew, vl);

                                    c += (int)vl;
                                }
                            }
                        }
                    }
                }
            }
        }

        for (r = 0; r < max_r; ++r) {
            for (c = 0; c < max_c; ++c) {
                total += out[r][c];
            }
        }
    }

    return total;
}
