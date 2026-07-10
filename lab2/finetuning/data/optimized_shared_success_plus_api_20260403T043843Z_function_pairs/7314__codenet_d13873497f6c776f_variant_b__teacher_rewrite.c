/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7314
 * Dataset record id: teacher::codenet_d13873497f6c776f_variant_b::grounded_direct_v1
 * sample_id: codenet_d13873497f6c776f_variant_b
 * split: test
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
void build_command_grid(const int *commands, int n, int rows, int cols, int grid[rows][cols]) {
    int r, c, i;

    if (rows <= 0 || cols <= 0 || grid == 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            grid[r][c] = 0;
        }
    }

    if (commands == 0 || n <= 0) {
        return;
    }

    for (i = 0; i < n; ++i) {
        int vertical = (i % rows) + 1;
        int cmd = commands[i];
        int base_row = (cmd >= 0 ? cmd : -cmd) % rows;

        for (r = base_row; r < rows; r += 2) {
            int *row_ptr = grid[r];
            for (c = 0; c < cols; ++c) {
                int acc = cmd + vertical + (r - base_row);
                if (r > 0) {
                    acc += grid[r - 1][c] / 4;
                }
                if (c > 0) {
                    acc += row_ptr[c - 1] / 4;
                }
                row_ptr[c] += acc;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_command_grid(const int *commands, int n, int rows, int cols, int grid[rows][cols]) {
    int r, c, i;

    if (rows <= 0 || cols <= 0 || grid == 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        int *row_ptr = grid[r];
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row_ptr + c, vzero, vl);
            c += (int)vl;
        }
    }

    if (commands == 0 || n <= 0) {
        return;
    }

    for (i = 0; i < n; ++i) {
        const int vertical = (i % rows) + 1;
        const int cmd = commands[i];
        const int abs_cmd = (cmd >= 0) ? cmd : -cmd;
        const int base_row0 = abs_cmd % rows;

        int start_r = base_row0;
        if (start_r == 0) {
            int *row0 = grid[0];
            const int base_add = cmd + vertical;
            for (c = 0; c < cols; ++c) {
                int acc = base_add;
                if (c > 0) {
                    acc += row0[c - 1] / 4;
                }
                row0[c] += acc;
            }
            start_r = 2;
        }

        r = start_r;
        while (r < rows) {
            const int rcount = (rows - r + 1) / 2;
            if (rcount <= 0) {
                break;
            }

            const size_t vl = __riscv_vsetvl_e32m1((size_t)rcount);
            const ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int) * 2;

            int *row_base = &grid[r][0];
            const int *prev_row_base = &grid[r - 1][0];

            const int base0 = cmd + vertical + (r - base_row0);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vid2 = __riscv_vsll_vx_u32m1(vid, 1, vl);
            vint32m1_t vstep = __riscv_vreinterpret_v_u32m1_i32m1(vid2);
            const vint32m1_t vbase_add = __riscv_vadd_vx_i32m1(vstep, base0, vl);

            vint32m1_t vprev = __riscv_vmv_v_x_i32m1(0, vl);
            for (c = 0; c < cols; ++c) {
                vint32m1_t vcur = __riscv_vlse32_v_i32m1(row_base + c, stride, vl);
                vint32m1_t vprev_row = __riscv_vlse32_v_i32m1(prev_row_base + c, stride, vl);

                vint32m1_t vprev_row_q = __riscv_vdiv_vx_i32m1(vprev_row, 4, vl);
                vint32m1_t vleft_q = __riscv_vdiv_vx_i32m1(vprev, 4, vl);

                vint32m1_t vacc = __riscv_vadd_vv_i32m1(vbase_add, vprev_row_q, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vleft_q, vl);

                vint32m1_t vnew = __riscv_vadd_vv_i32m1(vcur, vacc, vl);
                __riscv_vsse32_v_i32m1(row_base + c, stride, vnew, vl);

                vprev = vnew;
            }

            r += (int)(vl * 2);
        }
    }
}
