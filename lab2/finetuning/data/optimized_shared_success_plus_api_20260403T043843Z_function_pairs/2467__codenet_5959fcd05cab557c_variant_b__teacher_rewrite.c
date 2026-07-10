/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2467
 * Dataset record id: teacher::codenet_5959fcd05cab557c_variant_b::grounded_direct_v1
 * sample_id: codenet_5959fcd05cab557c_variant_b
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
void accumulate_grid_prefix_and_neighbors(const unsigned char *composite, int rows, int cols, int *prefix_count, int *neighbor_count) {
    int counter = 0;
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            if (!composite[idx]) {
                counter += 1;
            }
            prefix_count[idx] = counter;

            int local = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int nidx = rr_base + cc;
                    if (!composite[nidx]) {
                        local += 1;
                    }
                }
            }
            neighbor_count[idx] = local;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_grid_prefix_and_neighbors(const unsigned char *composite, int rows, int cols, int *prefix_count, int *neighbor_count)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    int zero_mask[total];

    int counter = 0;
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            int z = (composite[idx] == 0) ? 1 : 0;
            zero_mask[idx] = z;
            counter += z;
            prefix_count[idx] = counter;
        }
    }

    int stride = cols + 1;
    int integ[(rows + 1) * (cols + 1)];

    for (int c = 0; c <= cols; ++c) {
        integ[c] = 0;
    }
    for (int r = 1; r <= rows; ++r) {
        integ[r * stride] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        int row_sum = 0;
        int in_row = (r + 1) * stride;
        int up_row = r * stride;
        int src_row = r * cols;
        for (int c = 0; c < cols; ++c) {
            row_sum += zero_mask[src_row + c];
            integ[in_row + (c + 1)] = integ[up_row + (c + 1)] + row_sum;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int r1 = (r > 0) ? (r - 1) : 0;
        int r2 = (r + 1 < rows) ? (r + 1) : (rows - 1);

        const int *top = &integ[r1 * stride];
        const int *bot = &integ[(r2 + 1) * stride];

        if (cols == 1) {
            int c1 = 0;
            int c2 = 0;
            neighbor_count[row_base] = bot[c2 + 1] - top[c2 + 1] - bot[c1] + top[c1];
            continue;
        }

        {
            int c = 0;
            int c1 = 0;
            int c2 = 1;
            neighbor_count[row_base + c] = bot[c2 + 1] - top[c2 + 1] - bot[c1] + top[c1];
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t v_br = __riscv_vle32_v_i32m1(bot + c + 2, vl);
            vint32m1_t v_tr = __riscv_vle32_v_i32m1(top + c + 2, vl);
            vint32m1_t v_bl = __riscv_vle32_v_i32m1(bot + c - 1, vl);
            vint32m1_t v_tl = __riscv_vle32_v_i32m1(top + c - 1, vl);

            vint32m1_t v_sum = __riscv_vsub_vv_i32m1(v_br, v_tr, vl);
            v_sum = __riscv_vsub_vv_i32m1(v_sum, v_bl, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_tl, vl);

            __riscv_vse32_v_i32m1(neighbor_count + row_base + c, v_sum, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int c1 = c_last - 1;
            int c2 = c_last;
            neighbor_count[row_base + c_last] = bot[c2 + 1] - top[c2 + 1] - bot[c1] + top[c1];
        }
    }
}
