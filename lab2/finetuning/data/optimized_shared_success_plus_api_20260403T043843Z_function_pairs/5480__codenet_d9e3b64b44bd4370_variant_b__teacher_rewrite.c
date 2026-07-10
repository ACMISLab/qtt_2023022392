/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5480
 * Dataset record id: teacher::codenet_d9e3b64b44bd4370_variant_b::grounded_direct_v1
 * sample_id: codenet_d9e3b64b44bd4370_variant_b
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
int count_increasing_matrix_walks(
    int rows,
    int cols,
    const int grid[rows][cols],
    int steps,
    int target_sum,
    int max_states,
    int q_r[],
    int q_c[],
    int q_sum[],
    int q_len[],
    int q_last[]
) {
    int front = 0;
    int back = 0;
    int count = 0;
    int dr[4] = { -1, 1, 0, 0 };
    int dc[4] = { 0, 0, -1, 1 };

    if (rows <= 0 || cols <= 0 || steps <= 0 || max_states <= 0) {
        return 0;
    }
    if (!grid || !q_r || !q_c || !q_sum || !q_len || !q_last) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            if (back >= max_states) {
                return count;
            }
            q_r[back] = r;
            q_c[back] = c;
            q_sum[back] = grid[r][c];
            q_len[back] = 1;
            q_last[back] = grid[r][c];
            back++;
            c++;
        }
        r++;
    }

    while (front < back) {
        int cr = q_r[front];
        int cc = q_c[front];
        int csum = q_sum[front];
        int clen = q_len[front];
        int clast = q_last[front];
        front++;

        if (clen == steps) {
            if (csum == target_sum) {
                count++;
            }
        } else {
            int k = 0;
            while (k < 4) {
                int nr = cr + dr[k];
                int nc = cc + dc[k];
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    const int *row_ptr = grid[nr];
                    int next_value = row_ptr[nc];
                    if (next_value > clast) {
                        if (back >= max_states) {
                            return count;
                        }
                        q_r[back] = nr;
                        q_c[back] = nc;
                        q_sum[back] = csum + next_value;
                        q_len[back] = clen + 1;
                        q_last[back] = next_value;
                        back++;
                    }
                }
                k++;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_matrix_walks(int rows, int cols, const int grid[rows][cols], int steps, int target_sum, int max_states, int q_r[], int q_c[], int q_sum[], int q_len[], int q_last[])
{
    int front = 0;
    int back = 0;
    int count = 0;
    int dr[4] = { -1, 1, 0, 0 };
    int dc[4] = { 0, 0, -1, 1 };

    if (rows <= 0 || cols <= 0 || steps <= 0 || max_states <= 0) {
        return 0;
    }
    if (!grid || !q_r || !q_c || !q_sum || !q_len || !q_last) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int idx_buf[(int)vlmax];
    for (size_t t = 0; t < vlmax; ++t) {
        idx_buf[t] = (int)t;
    }
    vint32m1_t v_idx = __riscv_vle32_v_i32m1(idx_buf, vlmax);

    int r = 0;
    while (r < rows) {
        const int *row_ptr = grid[r];
        int c = 0;
        while (c < cols) {
            if (back >= max_states) {
                return count;
            }

            int remain_cols = cols - c;
            int remain_states = max_states - back;
            int chunk = remain_cols < remain_states ? remain_cols : remain_states;
            size_t vl = __riscv_vsetvl_e32m1((size_t)chunk);

            vint32m1_t v_vals = __riscv_vle32_v_i32m1(row_ptr + c, vl);
            __riscv_vse32_v_i32m1(q_sum + back, v_vals, vl);
            __riscv_vse32_v_i32m1(q_last + back, v_vals, vl);

            vint32m1_t v_r = __riscv_vmv_v_x_i32m1(r, vl);
            __riscv_vse32_v_i32m1(q_r + back, v_r, vl);

            vint32m1_t v_one = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(q_len + back, v_one, vl);

            vint32m1_t v_c = __riscv_vadd_vx_i32m1(v_idx, c, vl);
            __riscv_vse32_v_i32m1(q_c + back, v_c, vl);

            int ivl = (int)vl;
            back += ivl;
            c += ivl;
        }
        r++;
    }

    while (front < back) {
        int cr = q_r[front];
        int cc = q_c[front];
        int csum = q_sum[front];
        int clen = q_len[front];
        int clast = q_last[front];
        front++;

        if (clen == steps) {
            if (csum == target_sum) {
                count++;
            }
        } else {
            int k = 0;
            while (k < 4) {
                int nr = cr + dr[k];
                int nc = cc + dc[k];
                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    int next_value = grid[nr][nc];
                    if (next_value > clast) {
                        if (back >= max_states) {
                            return count;
                        }
                        q_r[back] = nr;
                        q_c[back] = nc;
                        q_sum[back] = csum + next_value;
                        q_len[back] = clen + 1;
                        q_last[back] = next_value;
                        back++;
                    }
                }
                k++;
            }
        }
    }

    return count;
}
