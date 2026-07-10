/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0493
 * Dataset record id: teacher::codenet_0e5468bd303244b0_variant_b::grounded_direct_v1
 * sample_id: codenet_0e5468bd303244b0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void init_active_cells_and_neighbor_sums(const int *matrix, int rows, int cols, int *parent, int *set_size, int *neighbor_sum) {
    int r, c, dr, dc;
    if (!matrix || !parent || !set_size || !neighbor_sum || rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int sum = 0;

            if (matrix[idx] != 0) {
                parent[idx] = idx;
                set_size[idx] = 1;
            } else {
                parent[idx] = -1;
                set_size[idx] = 0;
            }

            for (dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                        continue;
                    }
                    sum += matrix[nr * cols + nc];
                }
            }

            neighbor_sum[idx] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_active_cells_and_neighbor_sums(const int *matrix, int rows, int cols, int *parent, int *set_size, int *neighbor_sum)
{
    int r, c, dr, dc;
    if (!matrix || !parent || !set_size || !neighbor_sum || rows <= 0 || cols <= 0) {
        return;
    }

    {
        const int total = rows * cols;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1(matrix + idx, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t v_idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)idx, vl);

            vuint32m1_t v_parent = __riscv_vmerge_vvm_u32m1(__riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl), v_idx, nz, vl);
            vuint32m1_t v_size = __riscv_vmerge_vvm_u32m1(__riscv_vmv_v_x_u32m1(0u, vl), __riscv_vmv_v_x_u32m1(1u, vl), nz, vl);

            __riscv_vse32_v_u32m1((uint32_t *)(parent + idx), v_parent, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(set_size + idx), v_size, vl);
            idx += (int)vl;
        }
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * cols;

        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (c = 0; c < cols; ++c) {
                int sum = 0;
                for (dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                            continue;
                        }
                        sum += matrix[nr * cols + nc];
                    }
                }
                neighbor_sum[row_base + c] = sum;
            }
            continue;
        }

        {
            int sum = 0;
            c = 0;
            for (dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                for (dc = 0; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    sum += matrix[nr * cols + nc];
                }
            }
            neighbor_sum[row_base] = sum;
        }

        {
            const int *up = matrix + (r - 1) * cols;
            const int *mid = matrix + row_base;
            const int *down = matrix + (r + 1) * cols;
            int col = 1;

            while (col < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - col));

                vint32m1_t up_left = __riscv_vle32_v_i32m1(up + col - 1, vl);
                vint32m1_t up_mid = __riscv_vle32_v_i32m1(up + col, vl);
                vint32m1_t up_right = __riscv_vle32_v_i32m1(up + col + 1, vl);

                vint32m1_t mid_left = __riscv_vle32_v_i32m1(mid + col - 1, vl);
                vint32m1_t mid_right = __riscv_vle32_v_i32m1(mid + col + 1, vl);

                vint32m1_t down_left = __riscv_vle32_v_i32m1(down + col - 1, vl);
                vint32m1_t down_mid = __riscv_vle32_v_i32m1(down + col, vl);
                vint32m1_t down_right = __riscv_vle32_v_i32m1(down + col + 1, vl);

                vint32m1_t sumv = __riscv_vadd_vv_i32m1(up_left, up_mid, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, up_right, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, mid_left, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, mid_right, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, down_left, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, down_mid, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, down_right, vl);

                __riscv_vse32_v_i32m1(neighbor_sum + row_base + col, sumv, vl);
                col += (int)vl;
            }
        }

        {
            int sum = 0;
            c = cols - 1;
            for (dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                for (dc = -1; dc <= 0; ++dc) {
                    int nc = c + dc;
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    sum += matrix[nr * cols + nc];
                }
            }
            neighbor_sum[row_base + c] = sum;
        }
    }
}
