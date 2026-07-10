/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7221
 * Dataset record id: teacher::codenet_18008b867424a354_variant_b::typed_lane_retry_v1
 * sample_id: codenet_18008b867424a354_variant_b
 * split: val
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
void walk_path_update_grid(
    const int *steps,
    int length,
    int rows,
    int cols,
    int start_row,
    int start_col,
    int parent[rows][cols],
    int visits[rows][cols],
    int neighborhood_sum[rows][cols]
) {
    if (steps == 0 || parent == 0 || visits == 0 || neighborhood_sum == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (start_row < 0) start_row = 0;
    if (start_row >= rows) start_row = rows - 1;
    if (start_col < 0) start_col = 0;
    if (start_col >= cols) start_col = cols - 1;

    int r = start_row;
    int c = start_col;
    if (parent[r][c] < 0) {
        parent[r][c] = r * cols + c;
    }
    visits[r][c] += 1;

    for (int i = 0; i < length; ++i) {
        int nr = r;
        int nc = c;
        int dir = steps[i] & 3;

        if (dir == 0) {
            nr = r - 1;
        } else if (dir == 1) {
            nc = c + 1;
        } else if (dir == 2) {
            nr = r + 1;
        } else {
            nc = c - 1;
        }

        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            continue;
        }

        if (parent[nr][nc] < 0) {
            parent[nr][nc] = r * cols + c;
        }

        r = nr;
        c = nc;
        visits[r][c] += 1;

        int local_total = 0;
        for (int rr = r - 1; rr <= r + 1; ++rr) {
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                local_total += visits[rr][cc];
            }
        }
        neighborhood_sum[r][c] += local_total;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void walk_path_update_grid(const int *steps, int length, int rows, int cols, int start_row, int start_col, int parent[rows][cols], int visits[rows][cols], int neighborhood_sum[rows][cols])
{
    if (steps == 0 || parent == 0 || visits == 0 || neighborhood_sum == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (start_row < 0) start_row = 0;
    if (start_row >= rows) start_row = rows - 1;
    if (start_col < 0) start_col = 0;
    if (start_col >= cols) start_col = cols - 1;

    int r = start_row;
    int c = start_col;

    if (parent[r][c] < 0) {
        parent[r][c] = r * cols + c;
    }
    visits[r][c] += 1;

    for (int i = 0; i < length; ++i) {
        int nr = r;
        int nc = c;
        int dir = steps[i] & 3;

        if (dir == 0) {
            nr = r - 1;
        } else if (dir == 1) {
            nc = c + 1;
        } else if (dir == 2) {
            nr = r + 1;
        } else {
            nc = c - 1;
        }

        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
            continue;
        }

        if (parent[nr][nc] < 0) {
            parent[nr][nc] = r * cols + c;
        }

        r = nr;
        c = nc;
        visits[r][c] += 1;

        int rr_start = r - 1;
        if (rr_start < 0) rr_start = 0;
        int rr_end = r + 1;
        if (rr_end >= rows) rr_end = rows - 1;

        int cc_start = c - 1;
        if (cc_start < 0) cc_start = 0;
        int cc_end = c + 1;
        if (cc_end >= cols) cc_end = cols - 1;

        size_t vl = __riscv_vsetvl_e32m1((size_t)(cc_end - cc_start + 1));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        for (int rr = rr_start; rr <= rr_end; ++rr) {
            vint32m1_t vvals = __riscv_vle32_v_i32m1(&visits[rr][cc_start], vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vvals, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        int local_total = __riscv_vmv_x_s_i32m1_i32(vred);
        neighborhood_sum[r][c] += local_total;
    }
}
