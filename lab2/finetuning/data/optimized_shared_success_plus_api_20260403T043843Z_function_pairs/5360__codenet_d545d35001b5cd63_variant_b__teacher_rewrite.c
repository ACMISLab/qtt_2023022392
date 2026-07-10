/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5360
 * Dataset record id: teacher::codenet_d545d35001b5cd63_variant_b::grounded_direct_v1
 * sample_id: codenet_d545d35001b5cd63_variant_b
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
int build_unique_neighbor_score(int rows, int cols,
                                const unsigned char grid[rows][cols],
                                int out[rows][cols])
{
    int r, c, k, rr, cc;
    int best = 0;

    if (rows <= 0 || cols <= 0 || grid == 0 || out == 0)
        return 0;

    int run[rows][cols];

    for (r = 0; r < rows; ++r) {
        int last[256];
        int left = 0;

        for (k = 0; k < 256; ++k)
            last[k] = -1;

        for (c = 0; c < cols; ++c) {
            int v = (int)grid[r][c];
            if (last[v] >= left)
                left = last[v] + 1;
            last[v] = c;
            run[r][c] = c - left + 1;
        }
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;

            for (rr = r0; rr <= r1; ++rr) {
                for (cc = c0; cc <= c1; ++cc)
                    sum += run[rr][cc];
            }

            out[r][c] = sum;
            if (sum > best)
                best = sum;
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_unique_neighbor_score(int rows, int cols, const unsigned char grid[rows][cols], int out[rows][cols])
{
    int r, c, k, rr, cc;
    int best = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);

    if (rows <= 0 || cols <= 0 || grid == 0 || out == 0)
        return 0;

    int run[rows][cols];

    for (r = 0; r < rows; ++r) {
        int last[256];
        int left = 0;

        for (k = 0; k < 256; ++k)
            last[k] = -1;

        for (c = 0; c < cols; ++c) {
            int v = (int)grid[r][c];
            if (last[v] >= left)
                left = last[v] + 1;
            last[v] = c;
            run[r][c] = c - left + 1;
        }
    }

    for (r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (c = 0; c < cols; ++c) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                int sum = 0;

                for (rr = r0; rr <= r1; ++rr) {
                    for (cc = c0; cc <= c1; ++cc)
                        sum += run[rr][cc];
                }

                out[r][c] = sum;
                if (sum > best)
                    best = sum;
            }
            continue;
        }

        {
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = 0;
            int c1 = 1;
            int sum = 0;

            for (rr = r0; rr <= r1; ++rr) {
                for (cc = c0; cc <= c1; ++cc)
                    sum += run[rr][cc];
            }

            out[r][0] = sum;
            if (sum > best)
                best = sum;
        }

        {
            c = 1;
            while (c <= cols - 2) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t up_l = __riscv_vle32_v_i32m1(&run[r - 1][c - 1], vl);
                vint32m1_t up_m = __riscv_vle32_v_i32m1(&run[r - 1][c], vl);
                vint32m1_t up_r = __riscv_vle32_v_i32m1(&run[r - 1][c + 1], vl);

                vint32m1_t md_l = __riscv_vle32_v_i32m1(&run[r][c - 1], vl);
                vint32m1_t md_m = __riscv_vle32_v_i32m1(&run[r][c], vl);
                vint32m1_t md_r = __riscv_vle32_v_i32m1(&run[r][c + 1], vl);

                vint32m1_t dn_l = __riscv_vle32_v_i32m1(&run[r + 1][c - 1], vl);
                vint32m1_t dn_m = __riscv_vle32_v_i32m1(&run[r + 1][c], vl);
                vint32m1_t dn_r = __riscv_vle32_v_i32m1(&run[r + 1][c + 1], vl);

                vint32m1_t up_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(up_l, up_m, vl), up_r, vl);
                vint32m1_t md_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(md_l, md_m, vl), md_r, vl);
                vint32m1_t dn_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(dn_l, dn_m, vl), dn_r, vl);

                vint32m1_t sum_vec = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(up_sum, md_sum, vl), dn_sum, vl);
                __riscv_vse32_v_i32m1(&out[r][c], sum_vec, vl);

                vint32m1_t init = __riscv_vmv_v_x_i32m1(best, vl1);
                vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(sum_vec, init, vl);
                int lane0[1];
                __riscv_vse32_v_i32m1(lane0, red, vl1);
                best = lane0[0];

                c += (int)vl;
            }
        }

        {
            int c_last = cols - 1;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = c_last - 1;
            int c1 = c_last;
            int sum = 0;

            for (rr = r0; rr <= r1; ++rr) {
                for (cc = c0; cc <= c1; ++cc)
                    sum += run[rr][cc];
            }

            out[r][c_last] = sum;
            if (sum > best)
                best = sum;
        }
    }

    return best;
}
