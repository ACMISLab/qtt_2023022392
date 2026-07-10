/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1619
 * Dataset record id: teacher::codenet_39bec7ff972be87c_variant_b::grounded_direct_v1
 * sample_id: codenet_39bec7ff972be87c_variant_b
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
int matrix_neighborhood_path_cost(const int *grid, int rows, int cols,
                                  const int *transition_cost, int transition_stride,
                                  int *workspace) {
    if (!grid || !transition_cost || !workspace || rows <= 0 || cols <= 0 || transition_stride < cols) {
        return -1;
    }

    int *dp = workspace;
    int *next = workspace + cols;

    const int *first_row = grid;
    for (int c = 0; c < cols; ++c) {
        int left = first_row[(c == 0) ? 0 : (c - 1)];
        int mid = first_row[c];
        int right = first_row[(c + 1 < cols) ? (c + 1) : (cols - 1)];
        dp[c] = left + (mid << 1) + right;
    }

    for (int r = 1; r < rows; ++r) {
        const int *row = grid + r * cols;
        const int *prev_row = grid + (r - 1) * cols;

        for (int c = 0; c < cols; ++c) {
            next[c] = 0x3f3f3f3f;
        }

        for (int from = 0; from < cols; ++from) {
            int base = dp[from];
            const int *penalty = transition_cost + from * transition_stride;

            for (int to = 0; to < cols; ++to) {
                int left = row[(to == 0) ? 0 : (to - 1)];
                int mid = row[to];
                int right = row[(to + 1 < cols) ? (to + 1) : (cols - 1)];
                int up = prev_row[to];
                int neighborhood = left + mid + right + up;
                int candidate = base + penalty[to] + neighborhood;

                if (candidate < next[to]) {
                    next[to] = candidate;
                }
            }
        }

        for (int c = 0; c < cols; ++c) {
            dp[c] = next[c];
        }
    }

    int best = dp[0];
    for (int c = 1; c < cols; ++c) {
        if (dp[c] < best) {
            best = dp[c];
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighborhood_path_cost(const int *grid, int rows, int cols, const int *transition_cost, int transition_stride, int *workspace)
{
    if (!grid || !transition_cost || !workspace || rows <= 0 || cols <= 0 || transition_stride < cols) {
        return -1;
    }

    int *dp = workspace;
    int *next = workspace + cols;

    const int INF = 0x3f3f3f3f;

    const int *first_row = grid;
    if (cols == 1) {
        dp[0] = first_row[0] * 4;
    } else {
        dp[0] = first_row[0] + (first_row[0] << 1) + first_row[1];

        int c = 1;
        while (c < cols - 1) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)((cols - 1) - c));
            vint32m1_t vleft = __riscv_vle32_v_i32m1((const int *)(first_row + (c - 1)), vl);
            vint32m1_t vmid = __riscv_vle32_v_i32m1((const int *)(first_row + c), vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1((const int *)(first_row + (c + 1)), vl);

            vint32m1_t vmid2 = __riscv_vadd_vv_i32m1(vmid, vmid, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vmid2, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

            __riscv_vse32_v_i32m1((int *)(dp + c), vsum, vl);
            c += (int)vl;
        }

        dp[cols - 1] = first_row[cols - 2] + (first_row[cols - 1] << 1) + first_row[cols - 1];
    }

    for (int r = 1; r < rows; ++r) {
        const int *row = grid + r * cols;
        const int *prev_row = grid + (r - 1) * cols;

        int fill = 0;
        while (fill < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - fill));
            vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
            __riscv_vse32_v_i32m1((int *)(next + fill), vinf, vl);
            fill += (int)vl;
        }

        for (int from = 0; from < cols; ++from) {
            int base = dp[from];
            const int *penalty = transition_cost + from * transition_stride;

            if (cols == 1) {
                int neighborhood0 = row[0] + row[0] + row[0] + prev_row[0];
                int cand0 = base + penalty[0] + neighborhood0;
                if (cand0 < next[0]) next[0] = cand0;
                continue;
            }

            {
                int neighborhood0 = row[0] + row[0] + row[1] + prev_row[0];
                int cand0 = base + penalty[0] + neighborhood0;
                if (cand0 < next[0]) next[0] = cand0;
            }

            int to = 1;
            while (to < cols - 1) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)((cols - 1) - to));

                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int *)(row + (to - 1)), vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1((const int *)(row + to), vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int *)(row + (to + 1)), vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1((const int *)(prev_row + to), vl);
                vint32m1_t vpen = __riscv_vle32_v_i32m1((const int *)(penalty + to), vl);

                vint32m1_t vnb = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                vnb = __riscv_vadd_vv_i32m1(vnb, vright, vl);
                vnb = __riscv_vadd_vv_i32m1(vnb, vup, vl);

                vint32m1_t vcand = __riscv_vadd_vv_i32m1(vnb, vpen, vl);
                vcand = __riscv_vadd_vx_i32m1(vcand, base, vl);

                vint32m1_t vnext = __riscv_vle32_v_i32m1((const int *)(next + to), vl);
                vnext = __riscv_vmin_vv_i32m1(vnext, vcand, vl);
                __riscv_vse32_v_i32m1((int *)(next + to), vnext, vl);

                to += (int)vl;
            }

            {
                int last = cols - 1;
                int neighborhoodL = row[cols - 2] + row[last] + row[last] + prev_row[last];
                int candL = base + penalty[last] + neighborhoodL;
                if (candL < next[last]) next[last] = candL;
            }
        }

        int copy = 0;
        while (copy < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - copy));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int *)(next + copy), vl);
            __riscv_vse32_v_i32m1((int *)(dp + copy), v, vl);
            copy += (int)vl;
        }
    }

    unsigned long vlmax = __riscv_vsetvl_e32m1((unsigned long)cols);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(INF, vlmax);

    int base = 0;
    while (base < cols) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - base));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int *)(dp + base), vl);
        vbest = __riscv_vmin_vv_i32m1(vbest, v, vl);
        base += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(INF, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
