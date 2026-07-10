/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1110
 * Dataset record id: teacher::codenet_274bf0568b8e71b5_variant_b::grounded_direct_v1
 * sample_id: codenet_274bf0568b8e71b5_variant_b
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
int accumulate_blocked_heatmap(int rows, int cols, const int grid[rows][cols], int heat[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if (grid[i][j] < 0) {
                heat[i][j] = 0;
                continue;
            }

            int value = grid[i][j];

            if (i > 0 && grid[i - 1][j] >= 0) {
                value += heat[i - 1][j];
            }
            if (j > 0 && grid[i][j - 1] >= 0) {
                value += heat[i][j - 1];
            }
            if (i > 0 && j > 0 && grid[i - 1][j - 1] >= 0) {
                value -= heat[i - 1][j - 1] / 2;
            }

            heat[i][j] = value;
        }
    }

    int score = 0;
    for (int bi = 0; bi < rows; bi += 2) {
        for (int bj = 0; bj < cols; bj += 2) {
            int i_end = (bi + 2 < rows) ? (bi + 2) : rows;
            int j_end = (bj + 2 < cols) ? (bj + 2) : cols;
            int block_sum = 0;

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    block_sum += heat[i][j];
                }
            }

            score += block_sum;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_blocked_heatmap(int rows, int cols, const int grid[rows][cols], int heat[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if (grid[i][j] < 0) {
                heat[i][j] = 0;
                continue;
            }

            int value = grid[i][j];

            if (i > 0 && grid[i - 1][j] >= 0) {
                value += heat[i - 1][j];
            }
            if (j > 0 && grid[i][j - 1] >= 0) {
                value += heat[i][j - 1];
            }
            if (i > 0 && j > 0 && grid[i - 1][j - 1] >= 0) {
                value -= heat[i - 1][j - 1] / 2;
            }

            heat[i][j] = value;
        }
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vbool32_t m_all = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vlmax, vlmax);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < rows; ++i) {
        int j = 0;
        while (j < cols) {
            const size_t remaining = (size_t)(cols - j);
            const vbool32_t active =
                (remaining >= vlmax)
                    ? m_all
                    : __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            const vint32m1_t v = __riscv_vle32_v_i32m1_m(active, (const int32_t *)&heat[i][j], vlmax);
            vsum = __riscv_vadd_vv_i32m1_m(active, vsum, v, vlmax);
            j += (int)vlmax;
        }
    }

    const vint32m1_t vtotal =
        __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vtotal);
}
