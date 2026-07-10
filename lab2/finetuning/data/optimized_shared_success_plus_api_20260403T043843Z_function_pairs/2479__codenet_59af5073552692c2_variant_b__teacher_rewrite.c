/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2479
 * Dataset record id: teacher::codenet_59af5073552692c2_variant_b::grounded_direct_v1
 * sample_id: codenet_59af5073552692c2_variant_b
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
int smooth_block_fill(int rows, int cols, const int grid[rows][cols], int block_h, int block_w, int adjusted[rows][cols]) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int total_added = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int block_max = grid[br][bc];
            int block_sum = 0;
            int count = 0;

            for (int i = br; i < r_end; ++i) {
                for (int j = bc; j < c_end; ++j) {
                    int v = grid[i][j];
                    block_sum += v;
                    if (v > block_max) {
                        block_max = v;
                    }
                    ++count;
                }
            }

            int block_avg = block_sum / count;

            for (int i = br; i < r_end; ++i) {
                for (int j = bc; j < c_end; ++j) {
                    int center = grid[i][j];
                    int top = (i > 0) ? grid[i - 1][j] : center;
                    int bottom = (i + 1 < rows) ? grid[i + 1][j] : center;
                    int left = (j > 0) ? grid[i][j - 1] : center;
                    int right = (j + 1 < cols) ? grid[i][j + 1] : center;

                    int neighbor_avg = (top + bottom + left + right) / 4;
                    int target = block_avg;

                    if (neighbor_avg > target) {
                        target = neighbor_avg;
                    }
                    if (target > block_max) {
                        target = block_max;
                    }

                    adjusted[i][j] = target;
                    if (target > center) {
                        total_added += target - center;
                    }
                }
            }
        }
    }

    return total_added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_block_fill(int rows, int cols, const int grid[rows][cols], int block_h, int block_w, int adjusted[rows][cols])
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int total_added = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int block_max = grid[br][bc];
            const int block_rows = r_end - br;
            const int block_cols = c_end - bc;
            const int count = block_rows * block_cols;

            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_cols);
            vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint32m1_t vmax_acc = __riscv_vmv_v_x_i32m1(block_max, vlmax);

            for (int i = br; i < r_end; ++i) {
                int j = bc;
                while (j < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - j));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&grid[i][j], vl);
                    vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, __riscv_vwadd_vx_i64m2(v, 0, vl), vl);
                    vmax_acc = __riscv_vmax_vv_i32m1(vmax_acc, v, vl);
                    j += (int)vl;
                }
            }

            long long block_sum_ll;
            {
                vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vinit, vlmax);
                int64_t tmp[1];
                __riscv_vse64_v_i64m1(tmp, vred, 1);
                block_sum_ll = (long long)tmp[0];
            }
            {
                vint32m1_t vinit = __riscv_vmv_v_x_i32m1(block_max, vlmax);
                vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax_acc, vinit, vlmax);
                int32_t tmp[1];
                __riscv_vse32_v_i32m1(tmp, vred, 1);
                block_max = (int)tmp[0];
            }

            int block_avg = (int)(block_sum_ll / (long long)count);

            const int interior_start = bc > 1 ? bc : 1;
            const int interior_end = c_end < (cols - 1) ? c_end : (cols - 1);
            const int interior_len = interior_end - interior_start;

            size_t added_vlmax = (size_t)0;
            vint64m2_t vadded_acc;
            if (interior_len > 0) {
                added_vlmax = __riscv_vsetvl_e32m1((size_t)interior_len);
                vadded_acc = __riscv_vmv_v_x_i64m2(0, added_vlmax);
            }

            for (int i = br; i < r_end; ++i) {
                for (int j = bc; j < interior_start; ++j) {
                    int center = grid[i][j];
                    int top = (i > 0) ? grid[i - 1][j] : center;
                    int bottom = (i + 1 < rows) ? grid[i + 1][j] : center;
                    int left = (j > 0) ? grid[i][j - 1] : center;
                    int right = (j + 1 < cols) ? grid[i][j + 1] : center;

                    int neighbor_avg = (top + bottom + left + right) / 4;
                    int target = block_avg;
                    if (neighbor_avg > target) {
                        target = neighbor_avg;
                    }
                    if (target > block_max) {
                        target = block_max;
                    }

                    adjusted[i][j] = target;
                    if (target > center) {
                        total_added += target - center;
                    }
                }

                if (i > 0 && i + 1 < rows && interior_start < interior_end) {
                    int j = interior_start;
                    while (j < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - j));
                        vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)&grid[i][j], vl);
                        vint32m1_t vtop = __riscv_vle32_v_i32m1((const int32_t *)&grid[i - 1][j], vl);
                        vint32m1_t vbottom = __riscv_vle32_v_i32m1((const int32_t *)&grid[i + 1][j], vl);
                        vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)&grid[i][j - 1], vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)&grid[i][j + 1], vl);

                        vint32m1_t vsum_tb = __riscv_vadd_vv_i32m1(vtop, vbottom, vl);
                        vint32m1_t vsum_lr = __riscv_vadd_vv_i32m1(vleft, vright, vl);
                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vsum_tb, vsum_lr, vl);

                        vint32m1_t vneigh = __riscv_vdiv_vx_i32m1(vsum, 4, vl);
                        vint32m1_t vtarget = __riscv_vmax_vv_i32m1(vneigh, __riscv_vmv_v_x_i32m1(block_avg, vl), vl);
                        vtarget = __riscv_vmin_vv_i32m1(vtarget, __riscv_vmv_v_x_i32m1(block_max, vl), vl);

                        __riscv_vse32_v_i32m1((int32_t *)&adjusted[i][j], vtarget, vl);

                        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vtarget, vcenter, vl);
                        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vdelta, 0, vl);
                        vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vdelta, m_pos, vl);
                        if (interior_len > 0) {
                            vadded_acc = __riscv_vadd_vv_i64m2(vadded_acc, __riscv_vwadd_vx_i64m2(vpos, 0, vl), vl);
                        }

                        j += (int)vl;
                    }
                } else {
                    for (int j = interior_start; j < interior_end; ++j) {
                        int center = grid[i][j];
                        int top = (i > 0) ? grid[i - 1][j] : center;
                        int bottom = (i + 1 < rows) ? grid[i + 1][j] : center;
                        int left = grid[i][j - 1];
                        int right = grid[i][j + 1];

                        int neighbor_avg = (top + bottom + left + right) / 4;
                        int target = block_avg;
                        if (neighbor_avg > target) {
                            target = neighbor_avg;
                        }
                        if (target > block_max) {
                            target = block_max;
                        }

                        adjusted[i][j] = target;
                        if (target > center) {
                            total_added += target - center;
                        }
                    }
                }

                for (int j = interior_end; j < c_end; ++j) {
                    int center = grid[i][j];
                    int top = (i > 0) ? grid[i - 1][j] : center;
                    int bottom = (i + 1 < rows) ? grid[i + 1][j] : center;
                    int left = (j > 0) ? grid[i][j - 1] : center;
                    int right = (j + 1 < cols) ? grid[i][j + 1] : center;

                    int neighbor_avg = (top + bottom + left + right) / 4;
                    int target = block_avg;
                    if (neighbor_avg > target) {
                        target = neighbor_avg;
                    }
                    if (target > block_max) {
                        target = block_max;
                    }

                    adjusted[i][j] = target;
                    if (target > center) {
                        total_added += target - center;
                    }
                }
            }

            if (interior_len > 0) {
                vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vadded_acc, vinit, added_vlmax);
                int64_t tmp[1];
                __riscv_vse64_v_i64m1(tmp, vred, 1);
                total_added += (int)tmp[0];
            }
        }
    }

    return total_added;
}
