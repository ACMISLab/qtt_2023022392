/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3309
 * Dataset record id: teacher::codenet_7d9b728b9cfb139c_variant_b::grounded_direct_v1
 * sample_id: codenet_7d9b728b9cfb139c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int accumulate_next_after_marker_in_windows(int rows, int cols, const int grid[rows][cols], int marker) {
    int total = 0;
    int r = 1;

    if (rows < 3 || cols < 3) {
        return 0;
    }

    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int win[9];
            int k = 0;
            int dr = -1;

            while (dr <= 1) {
                int dc = -1;
                while (dc <= 1) {
                    win[k] = grid[r + dr][c + dc];
                    k++;
                    dc++;
                }
                dr++;
            }

            int i = 1;
            while (i < 9) {
                int key = win[i];
                int j = i - 1;
                while (j >= 0 && win[j] > key) {
                    win[j + 1] = win[j];
                    j--;
                }
                win[j + 1] = key;
                i++;
            }

            i = 0;
            while (i < 9 && win[i] < marker) {
                i++;
            }
            if (i < 9 && win[i] == marker) {
                while (i < 9 && win[i] == marker) {
                    i++;
                }
            }

            if (i < 9) {
                total += win[i];
            } else {
                total += win[8];
            }

            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_next_after_marker_in_windows(int rows, int cols, const int grid[rows][cols], int marker)
{
    if (rows < 3 || cols < 3) {
        return 0;
    }

    const int c_end = cols - 1;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1 = &grid[r - 1][0];
        const int *row_0 = &grid[r][0];
        const int *row_p1 = &grid[r + 1][0];

        int c = 1;
        while (c < c_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

            vint32m1_t m1_l = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
            vint32m1_t m1_m = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t m1_r = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);

            vint32m1_t z0_l = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
            vint32m1_t z0_m = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t z0_r = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);

            vint32m1_t p1_l = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
            vint32m1_t p1_m = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t p1_r = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

            vint32m1_t vmax = m1_l;
            vmax = __riscv_vmax_vv_i32m1(vmax, m1_m, vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, m1_r, vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, z0_l, vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, z0_m, vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, z0_r, vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, p1_l, vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, p1_m, vl);
            vmax = __riscv_vmax_vv_i32m1(vmax, p1_r, vl);

            vint32m1_t vmin_gt = __riscv_vmv_v_x_i32m1(INT32_MAX, vl);

            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(m1_l, marker, vl);
            vmin_gt = __riscv_vmin_vv_i32m1_m(m, vmin_gt, m1_l, vl);
            m = __riscv_vmsgt_vx_i32m1_b32(m1_m, marker, vl);
            vmin_gt = __riscv_vmin_vv_i32m1_m(m, vmin_gt, m1_m, vl);
            m = __riscv_vmsgt_vx_i32m1_b32(m1_r, marker, vl);
            vmin_gt = __riscv_vmin_vv_i32m1_m(m, vmin_gt, m1_r, vl);
            m = __riscv_vmsgt_vx_i32m1_b32(z0_l, marker, vl);
            vmin_gt = __riscv_vmin_vv_i32m1_m(m, vmin_gt, z0_l, vl);
            m = __riscv_vmsgt_vx_i32m1_b32(z0_m, marker, vl);
            vmin_gt = __riscv_vmin_vv_i32m1_m(m, vmin_gt, z0_m, vl);
            m = __riscv_vmsgt_vx_i32m1_b32(z0_r, marker, vl);
            vmin_gt = __riscv_vmin_vv_i32m1_m(m, vmin_gt, z0_r, vl);
            m = __riscv_vmsgt_vx_i32m1_b32(p1_l, marker, vl);
            vmin_gt = __riscv_vmin_vv_i32m1_m(m, vmin_gt, p1_l, vl);
            m = __riscv_vmsgt_vx_i32m1_b32(p1_m, marker, vl);
            vmin_gt = __riscv_vmin_vv_i32m1_m(m, vmin_gt, p1_m, vl);
            m = __riscv_vmsgt_vx_i32m1_b32(p1_r, marker, vl);
            vmin_gt = __riscv_vmin_vv_i32m1_m(m, vmin_gt, p1_r, vl);

            vbool32_t has_gt = __riscv_vmsne_vx_i32m1_b32(vmin_gt, INT32_MAX, vl);
            vint32m1_t vres = __riscv_vmerge_vvm_i32m1(vmax, vmin_gt, has_gt, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vres, vl);

            c += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
