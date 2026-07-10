/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3399
 * Dataset record id: teacher::codenet_813413ae83c83d9a_variant_b::grounded_direct_v1
 * sample_id: codenet_813413ae83c83d9a_variant_b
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
int label_positive_regions_with_neighborhood_sum(
    const int *grid,
    int rows,
    int cols,
    int *label,
    int *region_sum,
    int max_regions
) {
    if (!grid || !label || !region_sum || rows <= 0 || cols <= 0 || max_regions <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            label[r * cols + c] = 0;
        }
    }

    int total_cells = rows * cols;
    int stack[total_cells];
    int region_count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int start_idx = r * cols + c;
            if (grid[start_idx] <= 0 || label[start_idx] != 0) {
                continue;
            }

            if (region_count >= max_regions) {
                return region_count;
            }

            int region_id = region_count + 1;
            int top = 0;
            int accum = 0;

            label[start_idx] = region_id;
            stack[top++] = start_idx;

            while (top > 0) {
                int cur = stack[--top];
                int cr = cur / cols;
                int cc = cur % cols;

                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = cr + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }

                    int row_base = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = cc + dc;
                        if (nc < 0 || nc >= cols) {
                            continue;
                        }

                        int nidx = row_base + nc;
                        accum += grid[nidx];

                        if ((dr != 0 || dc != 0) && grid[nidx] > 0 && label[nidx] == 0) {
                            label[nidx] = region_id;
                            stack[top++] = nidx;
                        }
                    }
                }
            }

            region_sum[region_count] = accum;
            region_count++;
        }
    }

    return region_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int label_positive_regions_with_neighborhood_sum(const int *grid, int rows, int cols, int *label, int *region_sum, int max_regions)
{
    if (!grid || !label || !region_sum || rows <= 0 || cols <= 0 || max_regions <= 0) {
        return 0;
    }

    int total_cells = rows * cols;
    for (int i = 0; i < total_cells; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_cells - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(label + i), vzero, vl);
        i += (int)vl;
    }

    int stack[total_cells];
    int region_count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int start_idx = r * cols + c;
            if (grid[start_idx] <= 0 || label[start_idx] != 0) {
                continue;
            }

            if (region_count >= max_regions) {
                return region_count;
            }

            int region_id = region_count + 1;
            int top = 0;
            int accum = 0;

            label[start_idx] = region_id;
            stack[top++] = start_idx;

            while (top > 0) {
                int cur = stack[--top];
                int cr = cur / cols;
                int cc = cur % cols;
                if (cc > 0 && (cc + 1) < cols) {
                    size_t vl3 = __riscv_vsetvl_e32m1(3);
                    vint32m1_t v_acc3 = __riscv_vmv_v_x_i32m1(0, vl3);

                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = cr + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        int row_base = nr * cols;
                        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(grid + row_base + cc - 1), vl3);
                        v_acc3 = __riscv_vadd_vv_i32m1(v_acc3, v, vl3);

                        for (int dc = -1; dc <= 1; ++dc) {
                            if (dr == 0 && dc == 0) {
                                continue;
                            }
                            int nidx = row_base + (cc + dc);
                            if (grid[nidx] > 0 && label[nidx] == 0) {
                                label[nidx] = region_id;
                                stack[top++] = nidx;
                            }
                        }
                    }

                    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl3);
                    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(v_acc3, vacc, vl3);
                    int32_t sum_buf[1];
                    __riscv_vse32_v_i32m1(sum_buf, vsum, 1);
                    accum += sum_buf[0];
                } else {
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = cr + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }

                        int row_base = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = cc + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }

                            int nidx = row_base + nc;
                            accum += grid[nidx];

                            if ((dr != 0 || dc != 0) && grid[nidx] > 0 && label[nidx] == 0) {
                                label[nidx] = region_id;
                                stack[top++] = nidx;
                            }
                        }
                    }
                }
            }

            region_sum[region_count] = accum;
            region_count++;
        }
    }

    return region_count;
}
