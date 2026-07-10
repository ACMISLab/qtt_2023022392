/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1373
 * Dataset record id: teacher::codenet_311d62c50d872c7e_variant_b::grounded_direct_v1
 * sample_id: codenet_311d62c50d872c7e_variant_b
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
void block_segmented_accumulate(int rows, int cols, const int src[rows][cols], int block_h, int block_w, int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int bc = 0;
        int r_limit = br + block_h;
        if (r_limit > rows) {
            r_limit = rows;
        }

        while (bc < cols) {
            int c_limit = bc + block_w;
            if (c_limit > cols) {
                c_limit = cols;
            }

            int r = br;
            while (r < r_limit) {
                int c = bc;
                int run_sum = 0;

                while (c < c_limit) {
                    int v = src[r][c];
                    if (v == 0) {
                        run_sum = 0;
                        dst[r][c] = 0;
                    } else {
                        run_sum += v;
                        int up = (r > 0) ? src[r - 1][c] : 0;
                        int down = (r + 1 < rows) ? src[r + 1][c] : 0;
                        int left = (c > bc) ? src[r][c - 1] : 0;
                        int right = (c + 1 < c_limit) ? src[r][c + 1] : 0;
                        dst[r][c] = run_sum + up + down + left + right;
                    }
                    c++;
                }

                r++;
            }

            bc = c_limit;
        }

        br = r_limit;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_segmented_accumulate(int rows, int cols, const int src[rows][cols], int block_h, int block_w, int dst[rows][cols])
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    int br = 0;
    while (br < rows) {
        int r_limit = br + block_h;
        if (r_limit > rows) {
            r_limit = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_limit = bc + block_w;
            if (c_limit > cols) {
                c_limit = cols;
            }

            for (int r = br; r < r_limit; r++) {
                int width = c_limit - bc;

                if (width >= 3) {
                    int c = bc + 1;
                    int interior_end = c_limit - 1;
                    const int32_t *rowp = (const int32_t *)(const void *)src[r];
                    const int32_t *upp = (r > 0) ? (const int32_t *)(const void *)src[r - 1] : (const int32_t *)0;
                    const int32_t *downp = (r + 1 < rows) ? (const int32_t *)(const void *)src[r + 1] : (const int32_t *)0;
                    int32_t *dstp = (int32_t *)(void *)dst[r];

                    while (c < interior_end) {
                        size_t rem = (size_t)(interior_end - c);
                        size_t vl = __riscv_vsetvl_e32m1(rem);

                        vint32m1_t upv = (upp != (const int32_t *)0) ? __riscv_vle32_v_i32m1(upp + c, vl)
                                                                     : __riscv_vmv_v_x_i32m1(0, vl);
                        vint32m1_t downv = (downp != (const int32_t *)0) ? __riscv_vle32_v_i32m1(downp + c, vl)
                                                                         : __riscv_vmv_v_x_i32m1(0, vl);
                        vint32m1_t leftv = __riscv_vle32_v_i32m1(rowp + (c - 1), vl);
                        vint32m1_t rightv = __riscv_vle32_v_i32m1(rowp + (c + 1), vl);

                        vint32m1_t sum = __riscv_vadd_vv_i32m1(upv, downv, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, leftv, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, rightv, vl);

                        __riscv_vse32_v_i32m1(dstp + c, sum, vl);
                        c += (int)vl;
                    }
                }

                int run_sum = 0;
                const int *row = src[r];
                const int *up_row = (r > 0) ? src[r - 1] : (const int *)0;
                const int *down_row = (r + 1 < rows) ? src[r + 1] : (const int *)0;
                int *dst_row = dst[r];

                if (width <= 0) {
                    continue;
                }

                {
                    int c = bc;
                    int v = row[c];
                    if (v == 0) {
                        run_sum = 0;
                        dst_row[c] = 0;
                    } else {
                        run_sum += v;
                        int up = (up_row != (const int *)0) ? up_row[c] : 0;
                        int down = (down_row != (const int *)0) ? down_row[c] : 0;
                        int right = (width > 1) ? row[c + 1] : 0;
                        dst_row[c] = run_sum + up + down + right;
                    }
                }

                if (width >= 3) {
                    for (int c = bc + 1; c + 1 < c_limit; c++) {
                        int v = row[c];
                        if (v == 0) {
                            run_sum = 0;
                            dst_row[c] = 0;
                        } else {
                            run_sum += v;
                            dst_row[c] = run_sum + dst_row[c];
                        }
                    }
                } else if (width == 2) {
                    int c = bc + 1;
                    int v = row[c];
                    if (v == 0) {
                        run_sum = 0;
                        dst_row[c] = 0;
                    } else {
                        run_sum += v;
                        int up = (up_row != (const int *)0) ? up_row[c] : 0;
                        int down = (down_row != (const int *)0) ? down_row[c] : 0;
                        int left = row[c - 1];
                        dst_row[c] = run_sum + up + down + left;
                    }
                }

                if (width > 2) {
                    int c = c_limit - 1;
                    int v = row[c];
                    if (v == 0) {
                        run_sum = 0;
                        dst_row[c] = 0;
                    } else {
                        run_sum += v;
                        int up = (up_row != (const int *)0) ? up_row[c] : 0;
                        int down = (down_row != (const int *)0) ? down_row[c] : 0;
                        int left = row[c - 1];
                        dst_row[c] = run_sum + up + down + left;
                    }
                }
            }

            bc = c_limit;
        }

        br = r_limit;
    }
}
