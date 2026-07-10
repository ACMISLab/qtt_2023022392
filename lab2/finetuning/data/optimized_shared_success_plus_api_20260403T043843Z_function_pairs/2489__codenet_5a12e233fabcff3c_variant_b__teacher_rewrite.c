/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2489
 * Dataset record id: teacher::codenet_5a12e233fabcff3c_variant_b::grounded_direct_v1
 * sample_id: codenet_5a12e233fabcff3c_variant_b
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
int check_block_transition_consistency(int rows, int cols, const int matrix[rows][cols], int trigger_sum)
{
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int total_blocks = (rows - 1) * (cols - 1);
    int hot_blocks = 0;

    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int block_sum = matrix[r][c] + matrix[r + 1][c] +
                            matrix[r][c + 1] + matrix[r + 1][c + 1];
            if (block_sum >= trigger_sum) {
                hot_blocks++;
            }
        }
    }

    int all_hot = (hot_blocks == total_blocks);

    for (int r = 0; r < rows - 1; ++r) {
        for (int c = 0; c < cols - 1; ++c) {
            int rising_diagonal = matrix[r][c] + matrix[r + 1][c + 1];
            int falling_diagonal = matrix[r + 1][c] + matrix[r][c + 1];
            if (rising_diagonal > falling_diagonal && !all_hot) {
                return 0;
            }
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_block_transition_consistency(int rows, int cols, const int matrix[rows][cols], int trigger_sum)
{
    if (rows < 2 || cols < 2) {
        return 0;
    }

    int block_rows = rows - 1;
    int block_cols = cols - 1;
    int total_blocks = block_rows * block_cols;
    int hot_blocks = 0;

    for (int r = 0; r < block_rows; ++r) {
        const int32_t *row0 = (const int32_t *)&matrix[r][0];
        const int32_t *row1 = (const int32_t *)&matrix[r + 1][0];
        int c = 0;
        while (c < block_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - c));

            const int32_t *p00 = row0 + c;
            const int32_t *p10 = row1 + c;
            const int32_t *p01 = row0 + c + 1;
            const int32_t *p11 = row1 + c + 1;

            vint32m1_t v00 = __riscv_vle32_v_i32m1(p00, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(p10, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(p01, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(p11, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v10, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(v01, v11, vl);
            vint32m1_t block_sum_vec = __riscv_vadd_vv_i32m1(s0, s1, vl);

            vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(block_sum_vec, trigger_sum, vl);
            size_t lt_cnt = __riscv_vcpop_m_b32(lt, vl);
            hot_blocks += (int)(vl - lt_cnt);

            c += (int)vl;
        }
    }

    int all_hot = (hot_blocks == total_blocks);
    if (!all_hot) {
        for (int r = 0; r < block_rows; ++r) {
            const int32_t *row0 = (const int32_t *)&matrix[r][0];
            const int32_t *row1 = (const int32_t *)&matrix[r + 1][0];
            int c = 0;
            while (c < block_cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - c));

                const int32_t *p00 = row0 + c;
                const int32_t *p10 = row1 + c;
                const int32_t *p01 = row0 + c + 1;
                const int32_t *p11 = row1 + c + 1;

                vint32m1_t v00 = __riscv_vle32_v_i32m1(p00, vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1(p10, vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1(p01, vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1(p11, vl);

                vint32m1_t rising_vec = __riscv_vadd_vv_i32m1(v00, v11, vl);
                vint32m1_t falling_vec = __riscv_vadd_vv_i32m1(v10, v01, vl);

                vbool32_t bad = __riscv_vmslt_vv_i32m1_b32(falling_vec, rising_vec, vl);
                if (__riscv_vcpop_m_b32(bad, vl) != 0) {
                    return 0;
                }

                c += (int)vl;
            }
        }
    }

    return 1;
}
