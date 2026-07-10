/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2670
 * Dataset record id: teacher::codenet_6227b634e97261ea_variant_b::grounded_direct_v1
 * sample_id: codenet_6227b634e97261ea_variant_b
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
int neighborhood_blend_and_count(
    int rows,
    int cols,
    const int grid[rows][cols],
    int smoothed[rows][cols],
    int ones_rows[rows]
) {
    if (grid == 0 || smoothed == 0 || ones_rows == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        ones_rows[i] = 0;
    }

    int total_ones = 0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int sum = 0;
            int weight_sum = 0;

            for (int di = -1; di <= 1; ++di) {
                int r = i + di;
                if (r < 0 || r >= rows) {
                    continue;
                }

                for (int dj = -1; dj <= 1; ++dj) {
                    int c = j + dj;
                    if (c < 0 || c >= cols) {
                        continue;
                    }

                    int w = (di == 0 && dj == 0) ? 2 : 1;
                    sum += grid[r][c] * w;
                    weight_sum += w;
                }
            }

            int v = sum / weight_sum;
            smoothed[i][j] = v;
            if (v == 1) {
                ones_rows[i] += 1;
                total_ones += 1;
            }
        }
    }

    return total_ones;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_blend_and_count(int rows, int cols, const int grid[rows][cols], int smoothed[rows][cols], int ones_rows[rows])
{
    if (grid == 0 || smoothed == 0 || ones_rows == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_ones = 0;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);

    for (int i = 0; i < rows; ++i) {
        int row_ones = 0;

        if (i == 0 || i == rows - 1 || cols <= 2) {
            for (int j = 0; j < cols; ++j) {
                int sum = 0;
                int weight_sum = 0;

                for (int di = -1; di <= 1; ++di) {
                    int r = i + di;
                    if (r < 0 || r >= rows) {
                        continue;
                    }

                    for (int dj = -1; dj <= 1; ++dj) {
                        int c = j + dj;
                        if (c < 0 || c >= cols) {
                            continue;
                        }

                        int w = (di == 0 && dj == 0) ? 2 : 1;
                        sum += grid[r][c] * w;
                        weight_sum += w;
                    }
                }

                int v = sum / weight_sum;
                smoothed[i][j] = v;
                if (v == 1) {
                    ++row_ones;
                    ++total_ones;
                }
            }
        } else {
            for (int jb = 0; jb <= cols - 1; jb += (cols - 1)) {
                int sum = 0;
                int weight_sum = 0;

                for (int di = -1; di <= 1; ++di) {
                    int r = i + di;
                    if (r < 0 || r >= rows) {
                        continue;
                    }

                    for (int dj = -1; dj <= 1; ++dj) {
                        int c = jb + dj;
                        if (c < 0 || c >= cols) {
                            continue;
                        }

                        int w = (di == 0 && dj == 0) ? 2 : 1;
                        sum += grid[r][c] * w;
                        weight_sum += w;
                    }
                }

                int v = sum / weight_sum;
                smoothed[i][jb] = v;
                if (v == 1) {
                    ++row_ones;
                    ++total_ones;
                }
            }

            const int32_t *up = (const int32_t *)&grid[i - 1][0];
            const int32_t *mid = (const int32_t *)&grid[i][0];
            const int32_t *down = (const int32_t *)&grid[i + 1][0];
            int32_t *out = (int32_t *)&smoothed[i][0];

            vint32m1_t vcount = vzero;

            for (int j = 1; j < cols - 1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - j));

                vint32m1_t up_l = __riscv_vle32_v_i32m1(up + j - 1, vl);
                vint32m1_t up_m = __riscv_vle32_v_i32m1(up + j, vl);
                vint32m1_t up_r = __riscv_vle32_v_i32m1(up + j + 1, vl);

                vint32m1_t mid_l = __riscv_vle32_v_i32m1(mid + j - 1, vl);
                vint32m1_t mid_m = __riscv_vle32_v_i32m1(mid + j, vl);
                vint32m1_t mid_r = __riscv_vle32_v_i32m1(mid + j + 1, vl);

                vint32m1_t down_l = __riscv_vle32_v_i32m1(down + j - 1, vl);
                vint32m1_t down_m = __riscv_vle32_v_i32m1(down + j, vl);
                vint32m1_t down_r = __riscv_vle32_v_i32m1(down + j + 1, vl);

                vint32m1_t sum_v = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
                sum_v = __riscv_vadd_vv_i32m1(sum_v, up_r, vl);
                sum_v = __riscv_vadd_vv_i32m1(sum_v, mid_l, vl);
                sum_v = __riscv_vadd_vv_i32m1(sum_v, __riscv_vadd_vv_i32m1(mid_m, mid_m, vl), vl);
                sum_v = __riscv_vadd_vv_i32m1(sum_v, mid_r, vl);
                sum_v = __riscv_vadd_vv_i32m1(sum_v, down_l, vl);
                sum_v = __riscv_vadd_vv_i32m1(sum_v, down_m, vl);
                sum_v = __riscv_vadd_vv_i32m1(sum_v, down_r, vl);

                vint32m1_t v = __riscv_vdiv_vx_i32m1(sum_v, 10, vl);
                __riscv_vse32_v_i32m1(out + j, v, vl);

                vbool32_t meq1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, meq1, vl);
                vcount = __riscv_vadd_vv_i32m1(vcount, vone, vl);

                j += (int)vl;
            }

            const vint32m1_t vcnt = __riscv_vredsum_vs_i32m1_i32m1(vcount, vinit, vlmax);
            const int interior_ones = (int)__riscv_vmv_x_s_i32m1_i32(vcnt);
            row_ones += interior_ones;
            total_ones += interior_ones;
        }

        ones_rows[i] = row_ones;
    }

    return total_ones;
}
