/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3623
 * Dataset record id: teacher::codenet_8ae3cf74ec558f62_variant_b::grounded_direct_v1
 * sample_id: codenet_8ae3cf74ec558f62_variant_b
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
long long accumulate_block_retention(const int *height, int rows, int cols,
                                     int *row_left_max, int *row_right_max,
                                     int *col_up_max, int *col_down_max) {
    if (!height || !row_left_max || !row_right_max || !col_up_max || !col_down_max) {
        return 0;
    }
    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int run = height[base];
        row_left_max[base] = run;
        for (int c = 1; c < cols; ++c) {
            int idx = base + c;
            int h = height[idx];
            if (h > run) {
                run = h;
            }
            row_left_max[idx] = run;
        }

        run = height[base + cols - 1];
        row_right_max[base + cols - 1] = run;
        for (int c = cols - 2; c >= 0; --c) {
            int idx = base + c;
            int h = height[idx];
            if (h > run) {
                run = h;
            }
            row_right_max[idx] = run;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int run = height[c];
        col_up_max[c] = run;
        for (int r = 1; r < rows; ++r) {
            int idx = r * cols + c;
            int h = height[idx];
            if (h > run) {
                run = h;
            }
            col_up_max[idx] = run;
        }

        run = height[(rows - 1) * cols + c];
        col_down_max[(rows - 1) * cols + c] = run;
        for (int r = rows - 2; r >= 0; --r) {
            int idx = r * cols + c;
            int h = height[idx];
            if (h > run) {
                run = h;
            }
            col_down_max[idx] = run;
        }
    }

    long long total = 0;
    const int block = 4;
    for (int br = 1; br < rows - 1; br += block) {
        int r_end = br + block;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }
        for (int bc = 1; bc < cols - 1; bc += block) {
            int c_end = bc + block;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }
            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = base + c;
                    int level = row_left_max[idx] < row_right_max[idx] ? row_left_max[idx] : row_right_max[idx];
                    int v = col_up_max[idx] < col_down_max[idx] ? col_up_max[idx] : col_down_max[idx];
                    if (v < level) {
                        level = v;
                    }
                    if (level > height[idx]) {
                        total += (long long)(level - height[idx]);
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_block_retention(const int *height, int rows, int cols, int *row_left_max, int *row_right_max, int *col_up_max, int *col_down_max)
{
    if (!height || !row_left_max || !row_right_max || !col_up_max || !col_down_max) {
        return 0;
    }
    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int run = height[base];
        row_left_max[base] = run;
        for (int c = 1; c < cols; ++c) {
            int idx = base + c;
            int h = height[idx];
            if (h > run) {
                run = h;
            }
            row_left_max[idx] = run;
        }

        run = height[base + cols - 1];
        row_right_max[base + cols - 1] = run;
        for (int c = cols - 2; c >= 0; --c) {
            int idx = base + c;
            int h = height[idx];
            if (h > run) {
                run = h;
            }
            row_right_max[idx] = run;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int run = height[c];
        col_up_max[c] = run;
        for (int r = 1; r < rows; ++r) {
            int idx = r * cols + c;
            int h = height[idx];
            if (h > run) {
                run = h;
            }
            col_up_max[idx] = run;
        }

        run = height[(rows - 1) * cols + c];
        col_down_max[(rows - 1) * cols + c] = run;
        for (int r = rows - 2; r >= 0; --r) {
            int idx = r * cols + c;
            int h = height[idx];
            if (h > run) {
                run = h;
            }
            col_down_max[idx] = run;
        }
    }

    const int last_row = rows - 1;
    const int last_col = cols - 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint64m2_t v_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int r = 1; r < last_row; ++r) {
        int base = r * cols;
        int c = 1;
        while (c < last_col) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(last_col - c));
            int idx = base + c;

            vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)(row_left_max + idx), vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(row_right_max + idx), vl);
            vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)(col_up_max + idx), vl);
            vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)(col_down_max + idx), vl);
            vint32m1_t v_h = __riscv_vle32_v_i32m1((const int32_t *)(height + idx), vl);

            vint32m1_t v_level_lr = __riscv_vmin_vv_i32m1(v_left, v_right, vl);
            vint32m1_t v_level_ud = __riscv_vmin_vv_i32m1(v_up, v_down, vl);
            vint32m1_t v_level = __riscv_vmin_vv_i32m1(v_level_lr, v_level_ud, vl);

            vint32m1_t v_diff = __riscv_vsub_vv_i32m1(v_level, v_h, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v_diff, 0, vl);
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_pos = __riscv_vmerge_vvm_i32m1(v_zero, v_diff, m_pos, vl);

            vint64m2_t v_wide = __riscv_vwadd_vv_i64m2(v_pos, v_zero, vl);
            v_acc = __riscv_vadd_vv_i64m2(v_acc, v_wide, vl);

            c += (int)vl;
        }
    }

    vint64m1_t v_sum0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(v_acc, v_sum0, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);
}
