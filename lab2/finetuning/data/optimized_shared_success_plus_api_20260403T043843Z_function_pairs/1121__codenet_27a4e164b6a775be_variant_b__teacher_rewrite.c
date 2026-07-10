/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1121
 * Dataset record id: teacher::codenet_27a4e164b6a775be_variant_b::grounded_direct_v1
 * sample_id: codenet_27a4e164b6a775be_variant_b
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
int compute_first_greater_chain_sum(int rows, int cols, const int matrix[rows][cols], int chain_len[rows][cols]) {
    int total = 0;

    for (int r = rows - 1; r >= 0; --r) {
        for (int c = cols - 1; c >= 0; --c) {
            int next_r = -1;
            int next_c = -1;

            for (int j = c + 1; j < cols; ++j) {
                if (matrix[r][j] > matrix[r][c]) {
                    next_r = r;
                    next_c = j;
                    break;
                }
            }

            if (next_r < 0) {
                for (int i = r + 1; i < rows; ++i) {
                    if (matrix[i][c] > matrix[r][c]) {
                        next_r = i;
                        next_c = c;
                        break;
                    }
                }
            }

            if (next_r >= 0) {
                chain_len[r][c] = chain_len[next_r][next_c] + 1;
            } else {
                chain_len[r][c] = 1;
            }

            total += chain_len[r][c];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_first_greater_chain_sum(int rows, int cols, const int matrix[rows][cols], int chain_len[rows][cols])
{
    int total = 0;

    for (int r = rows - 1; r >= 0; --r) {
        for (int c = cols - 1; c >= 0; --c) {
            const int cur = matrix[r][c];
            int next_r = -1;
            int next_c = -1;

            int j = c + 1;
            while (j < cols) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
                const vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&matrix[r][j], vl);
                const vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, cur, vl);
                const long idx = __riscv_vfirst_m_b32(m, vl);
                if (idx >= 0) {
                    next_r = r;
                    next_c = j + (int)idx;
                    break;
                }
                j += (int)vl;
            }

            if (next_r < 0) {
                const ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(matrix[0][0]);
                int i = r + 1;
                while (i < rows) {
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
                    const vint32m1_t v =
                        __riscv_vlse32_v_i32m1((const int32_t *)&matrix[i][c], stride, vl);
                    const vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, cur, vl);
                    const long idx = __riscv_vfirst_m_b32(m, vl);
                    if (idx >= 0) {
                        next_r = i + (int)idx;
                        next_c = c;
                        break;
                    }
                    i += (int)vl;
                }
            }

            const int v = (next_r >= 0) ? (chain_len[next_r][next_c] + 1) : 1;
            chain_len[r][c] = v;
            total += v;
        }
    }

    return total;
}
