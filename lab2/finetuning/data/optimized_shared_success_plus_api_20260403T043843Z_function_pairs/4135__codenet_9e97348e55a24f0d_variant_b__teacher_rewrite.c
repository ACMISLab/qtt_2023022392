/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4135
 * Dataset record id: teacher::codenet_9e97348e55a24f0d_variant_b::grounded_direct_v1
 * sample_id: codenet_9e97348e55a24f0d_variant_b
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
void build_basin_and_neighbor_sums(
    int rows,
    int cols,
    const int parent_row[rows][cols],
    const int parent_col[rows][cols],
    int remain_children[rows][cols],
    const int base_value[rows][cols],
    long long basin_sum[rows][cols],
    long long neighbor_sum[rows][cols]
) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    int q_row[total];
    int q_col[total];
    unsigned char pushed[rows][cols];
    int head = 0;
    int tail = 0;

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            basin_sum[r][c] = (long long)base_value[r][c];
            pushed[r][c] = 0;
            if (remain_children[r][c] == 0) {
                q_row[tail] = r;
                q_col[tail] = c;
                tail++;
                pushed[r][c] = 1;
            }
            c++;
        }
        r++;
    }

    while (head < tail) {
        int cr = q_row[head];
        int cc = q_col[head];
        head++;

        int pr = parent_row[cr][cc];
        int pc = parent_col[cr][cc];

        if (pr < 0 || pr >= rows || pc < 0 || pc >= cols) {
            continue;
        }
        if (pr == cr && pc == cc) {
            continue;
        }

        basin_sum[pr][pc] += basin_sum[cr][cc];
        remain_children[pr][pc]--;

        if (remain_children[pr][pc] == 0 && !pushed[pr][pc]) {
            q_row[tail] = pr;
            q_col[tail] = pc;
            tail++;
            pushed[pr][pc] = 1;
        }
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            long long acc = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            acc += basin_sum[rr][cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }
            neighbor_sum[r][c] = acc;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_basin_and_neighbor_sums(int rows, int cols, const int parent_row[rows][cols], const int parent_col[rows][cols], int remain_children[rows][cols], const int base_value[rows][cols], long long basin_sum[rows][cols], long long neighbor_sum[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    int q_row[total];
    int q_col[total];
    unsigned char pushed[rows][cols];
    int head = 0;
    int tail = 0;

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            basin_sum[r][c] = (long long)base_value[r][c];
            pushed[r][c] = 0;
            if (remain_children[r][c] == 0) {
                q_row[tail] = r;
                q_col[tail] = c;
                tail++;
                pushed[r][c] = 1;
            }
        }
    }

    while (head < tail) {
        int cr = q_row[head];
        int cc = q_col[head];
        head++;

        int pr = parent_row[cr][cc];
        int pc = parent_col[cr][cc];

        if (pr < 0 || pr >= rows || pc < 0 || pc >= cols) {
            continue;
        }
        if (pr == cr && pc == cc) {
            continue;
        }

        basin_sum[pr][pc] += basin_sum[cr][cc];
        remain_children[pr][pc]--;

        if (remain_children[pr][pc] == 0 && !pushed[pr][pc]) {
            q_row[tail] = pr;
            q_col[tail] = pc;
            tail++;
            pushed[pr][pc] = 1;
        }
    }

    for (int r = 0; r < rows; r++) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; c++) {
                long long acc = 0;
                for (int rr = r - 1; rr <= r + 1; rr++) {
                    if (rr >= 0 && rr < rows) {
                        for (int cc = c - 1; cc <= c + 1; cc++) {
                            if (cc >= 0 && cc < cols) {
                                acc += basin_sum[rr][cc];
                            }
                        }
                    }
                }
                neighbor_sum[r][c] = acc;
            }
            continue;
        }

        {
            int c = 0;
            long long acc = 0;
            for (int rr = r - 1; rr <= r + 1; rr++) {
                for (int cc = c - 1; cc <= c + 1; cc++) {
                    if (cc >= 0 && cc < cols) {
                        acc += basin_sum[rr][cc];
                    }
                }
            }
            neighbor_sum[r][c] = acc;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(interior_end - c));

            vint64m1_t a00 = __riscv_vle64_v_i64m1((const int64_t *)&basin_sum[r - 1][c - 1], vl);
            vint64m1_t a01 = __riscv_vle64_v_i64m1((const int64_t *)&basin_sum[r - 1][c], vl);
            vint64m1_t a02 = __riscv_vle64_v_i64m1((const int64_t *)&basin_sum[r - 1][c + 1], vl);

            vint64m1_t a10 = __riscv_vle64_v_i64m1((const int64_t *)&basin_sum[r][c - 1], vl);
            vint64m1_t a11 = __riscv_vle64_v_i64m1((const int64_t *)&basin_sum[r][c], vl);
            vint64m1_t a12 = __riscv_vle64_v_i64m1((const int64_t *)&basin_sum[r][c + 1], vl);

            vint64m1_t a20 = __riscv_vle64_v_i64m1((const int64_t *)&basin_sum[r + 1][c - 1], vl);
            vint64m1_t a21 = __riscv_vle64_v_i64m1((const int64_t *)&basin_sum[r + 1][c], vl);
            vint64m1_t a22 = __riscv_vle64_v_i64m1((const int64_t *)&basin_sum[r + 1][c + 1], vl);

            vint64m1_t s0 = __riscv_vadd_vv_i64m1(a00, a01, vl);
            s0 = __riscv_vadd_vv_i64m1(s0, a02, vl);

            vint64m1_t s1 = __riscv_vadd_vv_i64m1(a10, a11, vl);
            s1 = __riscv_vadd_vv_i64m1(s1, a12, vl);

            vint64m1_t s2 = __riscv_vadd_vv_i64m1(a20, a21, vl);
            s2 = __riscv_vadd_vv_i64m1(s2, a22, vl);

            vint64m1_t sum = __riscv_vadd_vv_i64m1(s0, s1, vl);
            sum = __riscv_vadd_vv_i64m1(sum, s2, vl);

            __riscv_vse64_v_i64m1((int64_t *)&neighbor_sum[r][c], sum, vl);
            c += (int)vl;
        }

        if (cols > 1) {
            int c_right = cols - 1;
            long long acc = 0;
            for (int rr = r - 1; rr <= r + 1; rr++) {
                for (int cc = c_right - 1; cc <= c_right + 1; cc++) {
                    if (cc >= 0 && cc < cols) {
                        acc += basin_sum[rr][cc];
                    }
                }
            }
            neighbor_sum[r][c_right] = acc;
        }
    }
}
