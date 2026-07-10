/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5175
 * Dataset record id: teacher::codenet_ccb0191d44c9765e_variant_b::grounded_direct_v1
 * sample_id: codenet_ccb0191d44c9765e_variant_b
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
int compute_block_transition_dp(int rows, int cols, int value_count,
                                const int *grid,
                                const int *move_cost,
                                int *dp_out,
                                int *workspace) {
    if (rows <= 0 || cols <= 0 || value_count <= 0 ||
        grid == 0 || move_cost == 0 || dp_out == 0 || workspace == 0) {
        return 0;
    }

    for (int c = 0; c < cols; ++c) {
        int local = grid[c];
        if (c > 0) {
            local += grid[c - 1];
        }
        if (c + 1 < cols) {
            local += grid[c + 1];
        }
        dp_out[c] = local;
    }

    const int inf = 0x3f3f3f3f;

    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            workspace[c] = inf;
        }

        int prev_row_base = (r - 1) * cols;
        int curr_row_base = r * cols;

        for (int from = 0; from < cols; ++from) {
            int prev_value = grid[prev_row_base + from];
            int left = from - 2;
            int right = from + 2;

            if (left < 0) {
                left = 0;
            }
            if (right >= cols) {
                right = cols - 1;
            }

            for (int to = left; to <= right; ++to) {
                int block_sum = grid[curr_row_base + to] + grid[prev_row_base + to];
                if (to > 0) {
                    block_sum += grid[curr_row_base + to - 1] + grid[prev_row_base + to - 1];
                }

                int transition = 0;
                if (prev_value >= 0 && prev_value < value_count) {
                    transition = move_cost[prev_value * cols + to];
                }

                int jump = (to > from) ? (to - from) : (from - to);
                int candidate = dp_out[from] + block_sum + transition + jump;

                if (candidate < workspace[to]) {
                    workspace[to] = candidate;
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            dp_out[c] = workspace[c];
        }
    }

    int best = dp_out[0];
    for (int c = 1; c < cols; ++c) {
        if (dp_out[c] < best) {
            best = dp_out[c];
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_transition_dp(int rows, int cols, int value_count, const int *grid, const int *move_cost, int *dp_out, int *workspace)
{
    if (rows <= 0 || cols <= 0 || value_count <= 0 ||
        grid == 0 || move_cost == 0 || dp_out == 0 || workspace == 0) {
        return 0;
    }

    if (cols == 1) {
        dp_out[0] = grid[0];
    } else {
        dp_out[0] = grid[0] + grid[1];
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t v_mid = __riscv_vle32_v_i32m1((const int32_t *)(grid + c), vl);
            vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)(grid + c - 1), vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(grid + c + 1), vl);
            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_mid, v_left, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp_out + c), v_sum, vl);
            c += (int)vl;
        }
        dp_out[cols - 1] = grid[cols - 1] + grid[cols - 2];
    }

    const int inf = 0x3f3f3f3f;

    for (int r = 1; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v_inf = __riscv_vmv_v_x_i32m1(inf, vl);
            __riscv_vse32_v_i32m1((int32_t *)(workspace + c), v_inf, vl);
            c += (int)vl;
        }

        int prev_row_base = (r - 1) * cols;
        int curr_row_base = r * cols;

        for (int from = 0; from < cols; ++from) {
            int prev_value = grid[prev_row_base + from];
            int left = from - 2;
            int right = from + 2;

            if (left < 0) {
                left = 0;
            }
            if (right >= cols) {
                right = cols - 1;
            }

            int to_start = left;
            if (to_start == 0) {
                int block_sum0 = grid[curr_row_base] + grid[prev_row_base];
                int transition0 = 0;
                if (prev_value >= 0 && prev_value < value_count) {
                    transition0 = move_cost[prev_value * cols];
                }
                int candidate0 = dp_out[from] + block_sum0 + transition0 + from;
                if (candidate0 < workspace[0]) {
                    workspace[0] = candidate0;
                }
                to_start = 1;
            }

            if (to_start <= right) {
                int remaining = right - to_start + 1;
                int offset = 0;
                while (offset < remaining) {
                    int to_base = to_start + offset;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - offset));

                    vint32m1_t v_curr = __riscv_vle32_v_i32m1((const int32_t *)(grid + curr_row_base + to_base), vl);
                    vint32m1_t v_prev = __riscv_vle32_v_i32m1((const int32_t *)(grid + prev_row_base + to_base), vl);
                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_curr, v_prev, vl);

                    vint32m1_t v_curr_l = __riscv_vle32_v_i32m1((const int32_t *)(grid + curr_row_base + to_base - 1), vl);
                    vint32m1_t v_prev_l = __riscv_vle32_v_i32m1((const int32_t *)(grid + prev_row_base + to_base - 1), vl);
                    vint32m1_t v_left_sum = __riscv_vadd_vv_i32m1(v_curr_l, v_prev_l, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left_sum, vl);

                    vint32m1_t v_transition;
                    if (prev_value >= 0 && prev_value < value_count) {
                        const int *mc = move_cost + prev_value * cols + to_base;
                        v_transition = __riscv_vle32_v_i32m1((const int32_t *)mc, vl);
                    } else {
                        v_transition = __riscv_vmv_v_x_i32m1(0, vl);
                    }

                    vint32m1_t v_candidate = __riscv_vadd_vv_i32m1(v_sum, v_transition, vl);
                    v_candidate = __riscv_vadd_vx_i32m1(v_candidate, dp_out[from], vl);

                    vuint32m1_t v_to = __riscv_vid_v_u32m1(vl);
                    v_to = __riscv_vadd_vx_u32m1(v_to, (uint32_t)to_base, vl);
                    vuint32m1_t v_d1 = __riscv_vsub_vx_u32m1(v_to, (uint32_t)from, vl);
                    vuint32m1_t v_d2 = __riscv_vrsub_vx_u32m1(v_to, (uint32_t)from, vl);
                    vuint32m1_t v_jump_u = __riscv_vminu_vv_u32m1(v_d1, v_d2, vl);
                    vint32m1_t v_jump = __riscv_vreinterpret_v_u32m1_i32m1(v_jump_u);
                    v_candidate = __riscv_vadd_vv_i32m1(v_candidate, v_jump, vl);

                    vint32m1_t v_ws = __riscv_vle32_v_i32m1((const int32_t *)(workspace + to_base), vl);
                    v_ws = __riscv_vmin_vv_i32m1(v_ws, v_candidate, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(workspace + to_base), v_ws, vl);

                    offset += (int)vl;
                }
            }
        }

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v_ws = __riscv_vle32_v_i32m1((const int32_t *)(workspace + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp_out + c), v_ws, vl);
            c += (int)vl;
        }
    }

    int best = dp_out[0];
    for (int c = 1; c < cols; ++c) {
        if (dp_out[c] < best) {
            best = dp_out[c];
        }
    }

    return best;
}
