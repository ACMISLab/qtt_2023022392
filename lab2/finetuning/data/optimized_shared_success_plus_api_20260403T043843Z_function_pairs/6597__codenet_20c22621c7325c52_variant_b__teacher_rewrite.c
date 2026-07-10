/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6597
 * Dataset record id: teacher::codenet_20c22621c7325c52_variant_b::typed_lane_retry_v1
 * sample_id: codenet_20c22621c7325c52_variant_b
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
int smooth_grid_until_stable(int rows, int cols, int grid[rows][cols], int max_rounds) {
    if (rows < 3 || cols < 3 || max_rounds <= 0) {
        return 0;
    }

    int rounds = 0;
    int updates = 0;
    int changed = 1;

    while (changed && rounds < max_rounds) {
        changed = 0;

        for (int br = 1; br < rows - 1; br += 2) {
            int r_end = br + 2;
            if (r_end > rows - 1) {
                r_end = rows - 1;
            }

            for (int bc = 1; bc < cols - 1; bc += 4) {
                int c_end = bc + 4;
                if (c_end > cols - 1) {
                    c_end = cols - 1;
                }

                for (int r = br; r < r_end; ++r) {
                    for (int c = c_end - 1; c >= bc; --c) {
                        int center = grid[r][c];
                        int neighbor_sum = grid[r - 1][c] + grid[r + 1][c]
                                         + grid[r][c - 1] + grid[r][c + 1];
                        int target = (neighbor_sum + 2) / 4;
                        int next = center;

                        if (target > center + 1) {
                            next = center + 1;
                        } else if (target < center - 1) {
                            next = center - 1;
                        } else {
                            next = target;
                        }

                        if (next != center) {
                            grid[r][c] = next;
                            changed = 1;
                            ++updates;
                        }
                    }
                }
            }
        }

        ++rounds;
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_grid_until_stable(int rows, int cols, int grid[rows][cols], int max_rounds)
{
    if (rows < 3 || cols < 3 || max_rounds <= 0) {
        return 0;
    }

    int updates = 0;
    int rounds = 0;
    int changed = 1;

    while (changed && rounds < max_rounds) {
        changed = 0;

        const ptrdiff_t stride_bytes = (ptrdiff_t)(4 * (int)sizeof(int));

        for (int r = 1; r < rows - 1; ++r) {
            const int c_last = cols - 2;

            for (int offset = 3; offset >= 0; --offset) {
                const int c_start = 1 + offset;
                if (c_start > c_last) {
                    continue;
                }

                const int n = (c_last - c_start) / 4 + 1;
                const int32_t *center_base = (const int32_t *)&grid[r][c_start];

                const size_t vlmax = __riscv_vsetvlmax_e32m1();
                vuint32m1_t v_update_acc = __riscv_vmv_v_x_u32m1(0, vlmax);

                int i = 0;
                while (i < n) {
                    const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

                    const int32_t *p_center = center_base + (ptrdiff_t)(i * 4);
                    const int32_t *p_up = (const int32_t *)&grid[r - 1][c_start] + (ptrdiff_t)(i * 4);
                    const int32_t *p_down = (const int32_t *)&grid[r + 1][c_start] + (ptrdiff_t)(i * 4);
                    const int32_t *p_left = (const int32_t *)&grid[r][c_start - 1] + (ptrdiff_t)(i * 4);
                    const int32_t *p_right = (const int32_t *)&grid[r][c_start + 1] + (ptrdiff_t)(i * 4);

                    const vint32m1_t v_center = __riscv_vlse32_v_i32m1(p_center, stride_bytes, vl);
                    const vint32m1_t v_up = __riscv_vlse32_v_i32m1(p_up, stride_bytes, vl);
                    const vint32m1_t v_down = __riscv_vlse32_v_i32m1(p_down, stride_bytes, vl);
                    const vint32m1_t v_left = __riscv_vlse32_v_i32m1(p_left, stride_bytes, vl);
                    const vint32m1_t v_right = __riscv_vlse32_v_i32m1(p_right, stride_bytes, vl);

                    vint32m1_t v_neighbor_sum = __riscv_vadd_vv_i32m1(v_up, v_down, vl);
                    v_neighbor_sum = __riscv_vadd_vv_i32m1(v_neighbor_sum, v_left, vl);
                    v_neighbor_sum = __riscv_vadd_vv_i32m1(v_neighbor_sum, v_right, vl);

                    v_neighbor_sum = __riscv_vadd_vx_i32m1(v_neighbor_sum, 2, vl);
                    vint32m1_t v_target = __riscv_vdiv_vx_i32m1(v_neighbor_sum, 4, vl);

                    const vint32m1_t v_upper = __riscv_vadd_vx_i32m1(v_center, 1, vl);
                    const vint32m1_t v_lower = __riscv_vadd_vx_i32m1(v_center, -1, vl);

                    v_target = __riscv_vmin_vv_i32m1(v_target, v_upper, vl);
                    const vint32m1_t v_next = __riscv_vmax_vv_i32m1(v_target, v_lower, vl);

                    __riscv_vsse32_v_i32m1((int32_t *)p_center, stride_bytes, v_next, vl);

                    const vbool32_t m_changed = __riscv_vmsne_vv_i32m1_b32(v_next, v_center, vl);
                    const vuint32m1_t v_zero = __riscv_vmv_v_x_u32m1(0, vl);
                    const vuint32m1_t v_inc = __riscv_vmerge_vxm_u32m1(v_zero, 1u, m_changed, vl);
                    v_update_acc = __riscv_vadd_vv_u32m1(v_update_acc, v_inc, vl);

                    i += (int)vl;
                }

                const size_t vl1 = __riscv_vsetvl_e32m1(1);
                const vuint32m1_t v_z1 = __riscv_vmv_v_x_u32m1(0, vl1);
                const vuint32m1_t v_sum = __riscv_vredsum_vs_u32m1_u32m1(v_update_acc, v_z1, vlmax);
                const unsigned int count = __riscv_vmv_x_s_u32m1_u32(v_sum);

                if (count) {
                    changed = 1;
                    updates += (int)count;
                }
            }
        }

        ++rounds;
    }

    return updates;
}
