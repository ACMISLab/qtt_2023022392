/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1618
 * Dataset record id: teacher::codenet_39bec7ff972be87c_variant_a::grounded_direct_v1
 * sample_id: codenet_39bec7ff972be87c_variant_a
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
int reduce_strided_path_cost(const int *grid, int rows, int cols, int grid_stride,
                             const int *move_penalty, int penalty_stride,
                             int *state, int *next_state) {
    int r, c, prev;
    const int INF = 0x3f3f3f3f;

    if (!grid || !move_penalty || !state || !next_state) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || grid_stride < cols || penalty_stride < cols) {
        return -1;
    }

    for (c = 0; c < cols; ++c) {
        state[c] = grid[c];
    }

    for (r = 1; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            next_state[c] = INF;
        }

        for (prev = 0; prev < cols; ++prev) {
            int prev_cost = state[prev];
            int prev_val = grid[(r - 1) * grid_stride + prev];
            int penalty_row = (prev + (prev_val >= 0 ? prev_val : -prev_val)) % cols;

            for (c = 0; c < cols; ++c) {
                int cur_val = grid[r * grid_stride + c];
                int candidate = prev_cost + move_penalty[penalty_row * penalty_stride + c];

                if ((c & 1) == 0) {
                    candidate += cur_val;
                } else if (cur_val > 0) {
                    candidate += cur_val / 2;
                }

                if (candidate < next_state[c]) {
                    next_state[c] = candidate;
                }
            }
        }

        for (c = 0; c < cols; ++c) {
            state[c] = next_state[c];
        }
    }

    {
        int best = state[0];
        for (c = 1; c < cols; ++c) {
            if (state[c] < best) {
                best = state[c];
            }
        }
        return best;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_path_cost(const int *grid, int rows, int cols, int grid_stride, const int *move_penalty, int penalty_stride, int *state, int *next_state)
{
    const int INF = 0x3f3f3f3f;

    if (!grid || !move_penalty || !state || !next_state) {
        return -1;
    }
    if (rows <= 0 || cols <= 0 || grid_stride < cols || penalty_stride < cols) {
        return -1;
    }

    int c = 0;
    while (c < cols) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int *)(grid + c), vl);
        __riscv_vse32_v_i32m1((int *)(state + c), v, vl);
        c += (int)vl;
    }

    for (int r = 1; r < rows; ++r) {
        c = 0;
        while (c < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
            vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
            __riscv_vse32_v_i32m1((int *)(next_state + c), vinf, vl);
            c += (int)vl;
        }

        const int *grid_prev_row = grid + (r - 1) * grid_stride;
        const int *grid_row = grid + r * grid_stride;

        for (int prev = 0; prev < cols; ++prev) {
            int prev_cost = state[prev];
            int prev_val = grid_prev_row[prev];
            int abs_prev_val = (prev_val >= 0) ? prev_val : -prev_val;
            int penalty_row = (prev + abs_prev_val) % cols;
            const int *pen_row_ptr = move_penalty + penalty_row * penalty_stride;

            int base = 0;
            while (base < cols) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - base));

                vint32m1_t vpen = __riscv_vle32_v_i32m1((const int *)(pen_row_ptr + base), vl);
                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vpen, prev_cost, vl);

                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int *)(grid_row + base), vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (unsigned int)base, vl);
                vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1u, vl);
                vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);
                vbool32_t modd = __riscv_vmnot_m_b32(meven, vl);
                vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vcur, 0, vl);
                vbool32_t mhalf = __riscv_vmand_mm_b32(modd, mpos, vl);

                vint32m1_t vcand_even = __riscv_vadd_vv_i32m1(vcand, vcur, vl);
                vcand = __riscv_vmerge_vvm_i32m1(vcand, vcand_even, meven, vl);

                vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vcur, 1, vl);
                vint32m1_t vcand_half = __riscv_vadd_vv_i32m1(vcand, vhalf, vl);
                vcand = __riscv_vmerge_vvm_i32m1(vcand, vcand_half, mhalf, vl);

                vint32m1_t vnext = __riscv_vle32_v_i32m1((const int *)(next_state + base), vl);
                vnext = __riscv_vmin_vv_i32m1(vnext, vcand, vl);
                __riscv_vse32_v_i32m1((int *)(next_state + base), vnext, vl);

                base += (int)vl;
            }
        }

        c = 0;
        while (c < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int *)(next_state + c), vl);
            __riscv_vse32_v_i32m1((int *)(state + c), v, vl);
            c += (int)vl;
        }
    }

    unsigned long vlmax = __riscv_vsetvl_e32m1((unsigned long)cols);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(INF, vlmax);

    int base = 0;
    while (base < cols) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - base));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int *)(state + base), vl);
        vbest = __riscv_vmin_vv_i32m1(vbest, v, vl);
        base += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INF, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
