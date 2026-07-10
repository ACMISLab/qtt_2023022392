/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0424
 * Dataset record id: teacher::codenet_09b038667944c6e6_variant_b::grounded_direct_v1
 * sample_id: codenet_09b038667944c6e6_variant_b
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
int accumulate_tiled_neighbors(
    int rows,
    int cols,
    const int src[rows][cols],
    unsigned char active[rows][cols],
    int pivots[][2],
    int max_pivots,
    int dst[rows][cols])
{
    int pivot_count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            active[r][c] = 1;
            dst[r][c] = 0;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int neighborhood_sum = 0;

            if (active[r][c] && src[r][c] >= 0) {
                if (pivot_count < max_pivots) {
                    pivots[pivot_count][0] = r;
                    pivots[pivot_count][1] = c;
                    ++pivot_count;
                }
            }

            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    neighborhood_sum += src[r + dr][c + dc];
                }
            }
            dst[r][c] += neighborhood_sum;

            for (int j = 0; j < pivot_count; ++j) {
                int step_r = pivots[j][0] + 1;
                int step_c = pivots[j][1] + 1;
                int rr = r + step_r;
                int cc = c + step_c;

                while (rr < rows - 1 && cc < cols - 1) {
                    active[rr][cc] = 0;
                    dst[rr][cc] += neighborhood_sum;
                    rr += step_r;
                    cc += step_c;
                }

                if (((r + 1) % step_r == 0) && ((c + 1) % step_c == 0)) {
                    break;
                }
            }
        }
    }

    return pivot_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_tiled_neighbors(int rows,
                              int cols,
                              const int src[rows][cols],
                              unsigned char active[rows][cols],
                              int pivots[][2],
                              int max_pivots,
                              int dst[rows][cols])
{
    int pivot_count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            active[r][c] = 1;
        }

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&dst[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    size_t vl3 = __riscv_vsetvl_e32m1((size_t)3);

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int neighborhood_sum;

            if (active[r][c] && src[r][c] >= 0) {
                if (pivot_count < max_pivots) {
                    pivots[pivot_count][0] = r;
                    pivots[pivot_count][1] = c;
                    ++pivot_count;
                }
            }

            vint32m1_t v0 = __riscv_vle32_v_i32m1(&src[r - 1][c - 1], vl3);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(&src[r][c - 1], vl3);
            vint32m1_t v2 = __riscv_vle32_v_i32m1(&src[r + 1][c - 1], vl3);

            vint32m1_t v01 = __riscv_vadd_vv_i32m1(v0, v1, vl3);
            vint32m1_t v012 = __riscv_vadd_vv_i32m1(v01, v2, vl3);

            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl3);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(v012, vacc, vl3);

            int32_t partial = 0;
            __riscv_vse32_v_i32m1(&partial, vred, (size_t)1);
            neighborhood_sum = (int)partial;

            dst[r][c] += neighborhood_sum;

            for (int j = 0; j < pivot_count; ++j) {
                int step_r = pivots[j][0] + 1;
                int step_c = pivots[j][1] + 1;
                int rr = r + step_r;
                int cc = c + step_c;

                while (rr < rows - 1 && cc < cols - 1) {
                    active[rr][cc] = 0;
                    dst[rr][cc] += neighborhood_sum;
                    rr += step_r;
                    cc += step_c;
                }

                if (((r + 1) % step_r == 0) && ((c + 1) % step_c == 0)) {
                    break;
                }
            }
        }
    }

    return pivot_count;
}
