/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5174
 * Dataset record id: teacher::codenet_ccb0191d44c9765e_variant_a::grounded_direct_v1
 * sample_id: codenet_ccb0191d44c9765e_variant_a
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
int compute_grid_transition_cost(const int *grid, int rows, int cols,
                                 const int *move_cost, int move_cost_rows, int move_cost_cols,
                                 int *dp, int *next_dp) {
    if (!grid || !move_cost || !dp || !next_dp) return -1;
    if (rows <= 0 || cols <= 0 || move_cost_rows <= 0 || move_cost_cols < cols) return -1;

    for (int j = 0; j < cols; ++j) {
        dp[j] = grid[j];
    }

    for (int i = 1; i < rows; ++i) {
        for (int z = 0; z < cols; ++z) {
            next_dp[z] = -1;
        }

        const int *row_ptr = grid + i * cols;
        for (int j = 0; j < cols; ++j) {
            int cell = row_ptr[j];
            if (cell < 0 || cell >= move_cost_rows) continue;

            const int *cost_row = move_cost + cell * move_cost_cols;
            int base = dp[j] + cell;
            int parity = (i ^ j) & 1;

            for (int z = parity; z < cols; z += 2) {
                int candidate = base + cost_row[z];
                if (next_dp[z] == -1 || candidate < next_dp[z]) {
                    next_dp[z] = candidate;
                }
            }
            for (int z = parity ^ 1; z < cols; z += 2) {
                int candidate = base + cost_row[z];
                if (next_dp[z] == -1 || candidate < next_dp[z]) {
                    next_dp[z] = candidate;
                }
            }
        }

        for (int z = 0; z < cols; ++z) {
            if (next_dp[z] == -1) {
                next_dp[z] = dp[z];
            }
            dp[z] = next_dp[z];
        }
    }

    int best = dp[0];
    for (int z = 1; z < cols; ++z) {
        if (dp[z] < best) best = dp[z];
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_grid_transition_cost(const int *grid, int rows, int cols, const int *move_cost, int move_cost_rows, int move_cost_cols, int *dp, int *next_dp)
{
    if (!grid || !move_cost || !dp || !next_dp) return -1;
    if (rows <= 0 || cols <= 0 || move_cost_rows <= 0 || move_cost_cols < cols) return -1;

    int z = 0;
    while (z < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - z));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(grid + z), vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp + z), v, vl);
        z += (int)vl;
    }

    for (int i = 1; i < rows; ++i) {
        int p = 0;
        while (p < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - p));
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(next_dp + p), vneg1, vl);
            p += (int)vl;
        }

        const int *row_ptr = grid + i * cols;
        for (int j = 0; j < cols; ++j) {
            int cell = row_ptr[j];
            if (cell < 0 || cell >= move_cost_rows) continue;

            const int *cost_row = move_cost + cell * move_cost_cols;
            int base = dp[j] + cell;

            int t = 0;
            while (t < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - t));
                vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(cost_row + t), vl);
                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vcost, base, vl);
                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(next_dp + t), vl);

                vbool32_t m_uninit = __riscv_vmseq_vx_i32m1_b32(vcur, -1, vl);
                __riscv_vse32_v_i32m1_m(m_uninit, (int32_t *)(next_dp + t), vcand, vl);

                vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vcand, vcur, vl);
                __riscv_vse32_v_i32m1_m(m_lt, (int32_t *)(next_dp + t), vcand, vl);

                t += (int)vl;
            }
        }

        int k = 0;
        while (k < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - k));
            vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)(next_dp + k), vl);
            vbool32_t m_uninit = __riscv_vmseq_vx_i32m1_b32(vnext, -1, vl);
            vint32m1_t vdp = __riscv_vle32_v_i32m1((const int32_t *)(dp + k), vl);
            __riscv_vse32_v_i32m1_m(m_uninit, (int32_t *)(next_dp + k), vdp, vl);

            vnext = __riscv_vle32_v_i32m1((const int32_t *)(next_dp + k), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp + k), vnext, vl);
            k += (int)vl;
        }
    }

    int best = dp[0];
    for (int k = 1; k < cols; ++k) {
        if (dp[k] < best) best = dp[k];
    }
    return best;
}
