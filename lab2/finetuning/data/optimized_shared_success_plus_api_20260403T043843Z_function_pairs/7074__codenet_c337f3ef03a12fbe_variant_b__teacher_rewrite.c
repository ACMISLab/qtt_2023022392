/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7074
 * Dataset record id: teacher::codenet_c337f3ef03a12fbe_variant_b::grounded_direct_v1
 * sample_id: codenet_c337f3ef03a12fbe_variant_b
 * split: val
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
void compute_block_neighborhood_score(const int *grid, int rows, int cols, int block_h, int block_w, int *row_acc, int *col_acc, int *score) {
    if (!grid || !row_acc || !col_acc || !score || rows <= 0 || cols <= 0) {
        return;
    }

    if (block_h <= 0) block_h = 1;
    if (block_w <= 0) block_w = 1;

    for (int i = 0; i < rows; ++i) {
        row_acc[i] = 0;
    }
    for (int j = 0; j < cols; ++j) {
        col_acc[j] = 0;
    }

    for (int i = 0; i < rows; ++i) {
        const int *row_ptr = grid + i * cols;
        for (int j = 0; j < cols; ++j) {
            int bit = row_ptr[j] != 0;
            row_acc[i] += bit;
            col_acc[j] += bit;
        }
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) c_end = cols;

            for (int i = br; i < r_end; ++i) {
                int row_balance = row_acc[i] - (cols - row_acc[i]);

                for (int j = bc; j < c_end; ++j) {
                    int col_balance = col_acc[j] - (rows - col_acc[j]);
                    int idx = i * cols + j;
                    int center = grid[idx];
                    int neighbor_sum = 0;

                    for (int ni = i - 1; ni <= i + 1; ++ni) {
                        if (ni < 0 || ni >= rows) continue;
                        int base = ni * cols;

                        for (int nj = j - 1; nj <= j + 1; ++nj) {
                            if (nj < 0 || nj >= cols) continue;
                            if (ni == i && nj == j) continue;
                            neighbor_sum += grid[base + nj];
                        }
                    }

                    score[idx] = row_balance + col_balance + neighbor_sum - 8 * center;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_block_neighborhood_score(const int *grid, int rows, int cols, int block_h, int block_w, int *row_acc, int *col_acc, int *score) {
    if (!grid || !row_acc || !col_acc || !score || rows <= 0 || cols <= 0) {
        return;
    }

    if (block_h <= 0) block_h = 1;
    if (block_w <= 0) block_w = 1;
    (void)block_h;
    (void)block_w;

    for (int i = 0; i < rows; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(row_acc + i), vz, vl);
        i += (int)vl;
    }
    for (int j = 0; j < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(col_acc + j), vz, vl);
        j += (int)vl;
    }

    for (int i = 0; i < rows; ++i) {
        const int *row_ptr = grid + (ptrdiff_t)i * cols;
        int rsum = 0;
        for (int j = 0; j < cols; ++j) {
            int bit = row_ptr[j] != 0;
            rsum += bit;
            col_acc[j] += bit;
        }
        row_acc[i] = rsum;
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            int row_balance = row_acc[i] - (cols - row_acc[i]);
            for (int j = 0; j < cols; ++j) {
                int col_balance = col_acc[j] - (rows - col_acc[j]);
                int idx = i * cols + j;
                int center = grid[idx];
                int neighbor_sum = 0;

                for (int ni = i - 1; ni <= i + 1; ++ni) {
                    if (ni < 0 || ni >= rows) continue;
                    int base = ni * cols;

                    for (int nj = j - 1; nj <= j + 1; ++nj) {
                        if (nj < 0 || nj >= cols) continue;
                        if (ni == i && nj == j) continue;
                        neighbor_sum += grid[base + nj];
                    }
                }

                score[idx] = row_balance + col_balance + neighbor_sum - 8 * center;
            }
        }
        return;
    }

    {
        int i = 0;
        int row_balance = row_acc[i] - (cols - row_acc[i]);
        for (int j = 0; j < cols; ++j) {
            int col_balance = col_acc[j] - (rows - col_acc[j]);
            int idx = j;
            int center = grid[idx];
            int neighbor_sum = 0;

            for (int ni = i - 1; ni <= i + 1; ++ni) {
                if (ni < 0 || ni >= rows) continue;
                int base = ni * cols;
                for (int nj = j - 1; nj <= j + 1; ++nj) {
                    if (nj < 0 || nj >= cols) continue;
                    if (ni == i && nj == j) continue;
                    neighbor_sum += grid[base + nj];
                }
            }
            score[idx] = row_balance + col_balance + neighbor_sum - 8 * center;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        const int *top_ptr = grid + (ptrdiff_t)(i - 1) * cols;
        const int *mid_ptr = grid + (ptrdiff_t)i * cols;
        const int *bot_ptr = grid + (ptrdiff_t)(i + 1) * cols;
        int *score_row = score + (ptrdiff_t)i * cols;

        int row_balance = (row_acc[i] << 1) - cols;

        {
            int j = 0;
            int col_balance = (col_acc[j] << 1) - rows;
            int idx = i * cols + j;
            int center = grid[idx];
            int neighbor_sum = 0;

            for (int ni = i - 1; ni <= i + 1; ++ni) {
                if (ni < 0 || ni >= rows) continue;
                int base = ni * cols;
                for (int nj = j - 1; nj <= j + 1; ++nj) {
                    if (nj < 0 || nj >= cols) continue;
                    if (ni == i && nj == j) continue;
                    neighbor_sum += grid[base + nj];
                }
            }

            score_row[0] = (row_balance + col_balance) + neighbor_sum - 8 * center;
        }

        int j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

            vint32m1_t vcol = __riscv_vle32_v_i32m1((const int32_t *)(col_acc + j), vl);
            vint32m1_t vcol_bal = __riscv_vsub_vx_i32m1(__riscv_vmul_vx_i32m1(vcol, 2, vl), rows, vl);
            vint32m1_t vbase = __riscv_vadd_vx_i32m1(vcol_bal, row_balance, vl);

            vint32m1_t t0 = __riscv_vle32_v_i32m1((const int32_t *)(top_ptr + j - 1), vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1((const int32_t *)(top_ptr + j), vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1((const int32_t *)(top_ptr + j + 1), vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1((const int32_t *)(mid_ptr + j - 1), vl);
            vint32m1_t mc = __riscv_vle32_v_i32m1((const int32_t *)(mid_ptr + j), vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1((const int32_t *)(mid_ptr + j + 1), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(bot_ptr + j - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(bot_ptr + j), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(bot_ptr + j + 1), vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, t2, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, m0, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, mc, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, m2, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, b0, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, b1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, b2, vl);

            vint32m1_t vcenter9 = __riscv_vmul_vx_i32m1(mc, 9, vl);
            vint32m1_t vtmp = __riscv_vsub_vv_i32m1(vsum, vcenter9, vl);
            vint32m1_t vscore = __riscv_vadd_vv_i32m1(vbase, vtmp, vl);

            __riscv_vse32_v_i32m1((int32_t *)(score_row + j), vscore, vl);
            j += (int)vl;
        }

        {
            int jj = cols - 1;
            int col_balance = (col_acc[jj] << 1) - rows;
            int idx = i * cols + jj;
            int center = grid[idx];
            int neighbor_sum = 0;

            for (int ni = i - 1; ni <= i + 1; ++ni) {
                if (ni < 0 || ni >= rows) continue;
                int base = ni * cols;
                for (int nj = jj - 1; nj <= jj + 1; ++nj) {
                    if (nj < 0 || nj >= cols) continue;
                    if (ni == i && nj == jj) continue;
                    neighbor_sum += grid[base + nj];
                }
            }

            score_row[jj] = (row_balance + col_balance) + neighbor_sum - 8 * center;
        }
    }

    {
        int i = rows - 1;
        int row_balance = row_acc[i] - (cols - row_acc[i]);
        int base_i = i * cols;
        for (int j = 0; j < cols; ++j) {
            int col_balance = col_acc[j] - (rows - col_acc[j]);
            int idx = base_i + j;
            int center = grid[idx];
            int neighbor_sum = 0;

            for (int ni = i - 1; ni <= i + 1; ++ni) {
                if (ni < 0 || ni >= rows) continue;
                int base = ni * cols;
                for (int nj = j - 1; nj <= j + 1; ++nj) {
                    if (nj < 0 || nj >= cols) continue;
                    if (ni == i && nj == j) continue;
                    neighbor_sum += grid[base + nj];
                }
            }
            score[idx] = row_balance + col_balance + neighbor_sum - 8 * center;
        }
    }
}
