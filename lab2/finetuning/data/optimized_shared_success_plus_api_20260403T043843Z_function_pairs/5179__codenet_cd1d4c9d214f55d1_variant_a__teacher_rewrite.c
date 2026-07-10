/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5179
 * Dataset record id: teacher::codenet_cd1d4c9d214f55d1_variant_a::grounded_direct_v1
 * sample_id: codenet_cd1d4c9d214f55d1_variant_a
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
int grid_cost_reduction(const int *grid, int rows, int cols, int stride, int *state)
{
    if (grid == 0 || state == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int first = grid[0];
    state[0] = first > 0 ? first : 0;

    for (int c = 1; c < cols; ++c) {
        int v = grid[c];
        if (v < 0) {
            v = 0;
        }
        if ((c & 1) == 0 && v > state[c - 1]) {
            state[c] = state[c - 1] + (v - state[c - 1]) / 2;
        } else {
            state[c] = state[c - 1] + v;
        }
    }

    for (int r = 1; r < rows; ++r) {
        int base = r * stride;
        int head = grid[base];
        if (head < 0) {
            head = 0;
        }
        state[0] += head;

        for (int c = 1; c < cols; ++c) {
            int v = grid[base + c];
            if (v < 0) {
                v = 0;
            }

            int best = state[c] < state[c - 1] ? state[c] : state[c - 1];
            if (((r + c) % 3) == 0) {
                best += v / 2;
            } else {
                best += v;
            }
            if ((v % 5) == 0 && best > 0) {
                best -= 1;
            }
            state[c] = best;
        }
    }

    int even_col_sum = 0;
    for (int c = 0; c < cols; c += 2) {
        even_col_sum += state[c];
    }

    return state[cols - 1] + even_col_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_cost_reduction(const int *grid, int rows, int cols, int stride, int *state)
{
    if (grid == 0 || state == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int first = grid[0];
    state[0] = first > 0 ? first : 0;

    for (int c = 1; c < cols; ++c) {
        int v = grid[c];
        if (v < 0) {
            v = 0;
        }
        int prev = state[c - 1];
        if (((c & 1) == 0) && (v > prev)) {
            state[c] = prev + (v - prev) / 2;
        } else {
            state[c] = prev + v;
        }
    }

    for (int r = 1; r < rows; ++r) {
        int base = r * stride;
        int head = grid[base];
        if (head < 0) {
            head = 0;
        }
        state[0] += head;

        for (int c = 1; c < cols; ++c) {
            int v = grid[base + c];
            if (v < 0) {
                v = 0;
            }

            int best = state[c] < state[c - 1] ? state[c] : state[c - 1];
            if (((r + c) % 3) == 0) {
                best += v / 2;
            } else {
                best += v;
            }
            if ((v % 5) == 0 && best > 0) {
                best -= 1;
            }
            state[c] = best;
        }
    }

    int even_col_sum;
    {
        size_t n_even = (size_t)((cols + 1) / 2);
        ptrdiff_t stride_bytes = (ptrdiff_t)(2 * (ptrdiff_t)sizeof(int));

        size_t vlmax = __riscv_vsetvl_e32m1(n_even);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t idx = 0;
        while (idx < n_even) {
            size_t vl = __riscv_vsetvl_e32m1(n_even - idx);
            const int *p = state + (ptrdiff_t)(2 * (ptrdiff_t)idx);
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, stride_bytes, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            idx += vl;
        }

        vlmax = __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        even_col_sum = __riscv_vmv_x_s_i32m1_i32(vsum);
    }

    return state[cols - 1] + even_col_sum;
}
