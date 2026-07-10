/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2893
 * Dataset record id: teacher::codenet_6a751162c8fdc8ef_variant_b::grounded_direct_v1
 * sample_id: codenet_6a751162c8fdc8ef_variant_b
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
int count_frontier_with_target_sum(const int *grid, int rows, int cols,
                                   int start_row, int start_col,
                                   int frontier_depth, int target_sum,
                                   int *q_index, int *q_depth, int *q_sum,
                                   unsigned char *visited) {
    if (!grid || !q_index || !q_depth || !q_sum || !visited) {
        return 0;
    }
    if (rows <= 0 || cols <= 0 || frontier_depth < 0) {
        return 0;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        visited[i] = 0;
        i++;
    }

    int head = 0;
    int tail = 0;
    int matches = 0;
    int start_idx = start_row * cols + start_col;

    q_index[tail] = start_idx;
    q_depth[tail] = 0;
    q_sum[tail] = grid[start_idx];
    visited[start_idx] = 1;
    tail++;

    int dr[4] = { -1, 1, 0, 0 };
    int dc[4] = { 0, 0, -1, 1 };

    while (1) {
        if (head >= tail) {
            break;
        }

        int idx = q_index[head];
        int depth = q_depth[head];
        int acc = q_sum[head];
        head++;

        if (depth == frontier_depth) {
            if (acc == target_sum) {
                matches++;
            }
            while (head < tail) {
                if (q_depth[head] == frontier_depth && q_sum[head] == target_sum) {
                    matches++;
                }
                head++;
            }
            break;
        }

        int r = idx / cols;
        int c = idx - r * cols;
        int k = 0;
        while (k < 4) {
            int nr = r + dr[k];
            int nc = c + dc[k];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int nidx = nr * cols + nc;
                if (!visited[nidx]) {
                    visited[nidx] = 1;
                    q_index[tail] = nidx;
                    q_depth[tail] = depth + 1;
                    q_sum[tail] = acc + grid[nidx];
                    tail++;
                }
            }
            k++;
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_frontier_with_target_sum(const int *grid, int rows, int cols, int start_row, int start_col, int frontier_depth, int target_sum, int *q_index, int *q_depth, int *q_sum, unsigned char *visited)
{
    if (!grid || !q_index || !q_depth || !q_sum || !visited) {
        return 0;
    }
    if (rows <= 0 || cols <= 0 || frontier_depth < 0) {
        return 0;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(total - i));
        vuint8m8_t vzero = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(visited + i), vzero, vl);
        i += (int)vl;
    }

    int head = 0;
    int tail = 0;
    int matches = 0;
    int start_idx = start_row * cols + start_col;

    q_index[tail] = start_idx;
    q_depth[tail] = 0;
    q_sum[tail] = grid[start_idx];
    visited[start_idx] = 1;
    tail++;

    int dr[4] = { -1, 1, 0, 0 };
    int dc[4] = { 0, 0, -1, 1 };

    while (1) {
        if (head >= tail) {
            break;
        }

        int idx = q_index[head];
        int depth = q_depth[head];
        int acc = q_sum[head];
        head++;

        if (depth == frontier_depth) {
            if (acc == target_sum) {
                matches++;
            }

            int remaining = tail - head;
            if (remaining > 0) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

                int i = head;
                for (; i + (int)vlmax <= tail; i += (int)vlmax) {
                    vint32m1_t vdep = __riscv_vle32_v_i32m1((const int32_t *)(q_depth + i), vlmax);
                    vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(q_sum + i), vlmax);

                    vbool32_t mdep = __riscv_vmseq_vx_i32m1_b32(vdep, frontier_depth, vlmax);
                    vbool32_t msum = __riscv_vmseq_vx_i32m1_b32(vsum, target_sum, vlmax);
                    vbool32_t mboth = __riscv_vmand_mm_b32(mdep, msum, vlmax);
                    vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, mboth, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vlmax);
                }

                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                matches += (int)__riscv_vmv_x_s_i32m1_i32(vred);

                for (; i < tail; ++i) {
                    if (q_depth[i] == frontier_depth && q_sum[i] == target_sum) {
                        matches++;
                    }
                }
            }
            break;
        }

        int r = idx / cols;
        int c = idx - r * cols;
        int k = 0;
        while (k < 4) {
            int nr = r + dr[k];
            int nc = c + dc[k];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int nidx = nr * cols + nc;
                if (!visited[nidx]) {
                    visited[nidx] = 1;
                    q_index[tail] = nidx;
                    q_depth[tail] = depth + 1;
                    q_sum[tail] = acc + grid[nidx];
                    tail++;
                }
            }
            k++;
        }
    }

    return matches;
}
