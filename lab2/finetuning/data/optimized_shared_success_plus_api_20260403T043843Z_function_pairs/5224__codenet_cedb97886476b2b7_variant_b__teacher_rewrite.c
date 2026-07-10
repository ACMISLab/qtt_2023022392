/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5224
 * Dataset record id: teacher::codenet_cedb97886476b2b7_variant_b::grounded_direct_v1
 * sample_id: codenet_cedb97886476b2b7_variant_b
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
void propagate_grid_distances(
    int rows,
    int cols,
    const int cost[rows][cols],
    int start_row,
    int start_col,
    int blocked_value,
    int dist[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const int INF = 0x3f3f3f3f;
    const int total = rows * cols;
    int q_row[total];
    int q_col[total];
    unsigned char in_queue[rows][cols];
    int r;
    int c;

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            if (cost[r][c] == blocked_value) {
                dist[r][c] = -1;
            } else {
                dist[r][c] = INF;
            }
            in_queue[r][c] = 0;
        }
    }

    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return;
    }
    if (cost[start_row][start_col] == blocked_value) {
        return;
    }

    int head = 0;
    int tail = 0;
    int count = 0;
    const int dr[4] = { -1, 1, 0, 0 };
    const int dc[4] = { 0, 0, -1, 1 };

    dist[start_row][start_col] = 0;
    q_row[tail] = start_row;
    q_col[tail] = start_col;
    tail = (tail + 1) % total;
    in_queue[start_row][start_col] = 1;
    count = 1;

    while (count > 0) {
        int cr = q_row[head];
        int cc = q_col[head];
        int base = dist[cr][cc];
        int k;

        head = (head + 1) % total;
        --count;
        in_queue[cr][cc] = 0;

        for (k = 0; k < 4; ++k) {
            int nr = cr + dr[k];
            int nc = cc + dc[k];

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (dist[nr][nc] == -1) {
                continue;
            }

            int step = cost[nr][nc];
            if (step < 0) {
                step = 0;
            }

            long long candidate_ll = (long long)base + (long long)step;
            int candidate = candidate_ll > INF ? INF : (int)candidate_ll;

            if (candidate < dist[nr][nc]) {
                dist[nr][nc] = candidate;
                if (!in_queue[nr][nc]) {
                    q_row[tail] = nr;
                    q_col[tail] = nc;
                    tail = (tail + 1) % total;
                    in_queue[nr][nc] = 1;
                    ++count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void propagate_grid_distances(int rows, int cols, const int cost[rows][cols], int start_row, int start_col, int blocked_value, int dist[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const int INF = 0x3f3f3f3f;
    const int total = rows * cols;
    int q_row[total];
    int q_col[total];
    unsigned char in_queue[rows][cols];
    int r;
    int c;

    for (r = 0; r < rows; ++r) {
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vcost = __riscv_vle32_v_i32m1(&cost[r][c], vl);
            vbool32_t mblocked = __riscv_vmseq_vx_i32m1_b32(vcost, blocked_value, vl);
            vint32m1_t v_inf = __riscv_vmv_v_x_i32m1(INF, vl);
            vint32m1_t v_neg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            vint32m1_t vdist = __riscv_vmerge_vvm_i32m1(v_inf, v_neg1, mblocked, vl);
            __riscv_vse32_v_i32m1(&dist[r][c], vdist, vl);
            c += (int)vl;
        }

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(cols - c));
            vuint8m1_t v0 = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vse8_v_u8m1(&in_queue[r][c], v0, vl);
            c += (int)vl;
        }
    }

    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return;
    }
    if (cost[start_row][start_col] == blocked_value) {
        return;
    }

    int head = 0;
    int tail = 0;
    int count = 0;
    const int dr[4] = { -1, 1, 0, 0 };
    const int dc[4] = { 0, 0, -1, 1 };

    dist[start_row][start_col] = 0;
    q_row[tail] = start_row;
    q_col[tail] = start_col;
    tail = (tail + 1) % total;
    in_queue[start_row][start_col] = 1;
    count = 1;

    while (count > 0) {
        int cr = q_row[head];
        int cc = q_col[head];
        int base = dist[cr][cc];
        int k;

        head = (head + 1) % total;
        --count;
        in_queue[cr][cc] = 0;

        for (k = 0; k < 4; ++k) {
            int nr = cr + dr[k];
            int nc = cc + dc[k];

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (dist[nr][nc] == -1) {
                continue;
            }

            int step = cost[nr][nc];
            if (step < 0) {
                step = 0;
            }

            long long candidate_ll = (long long)base + (long long)step;
            int candidate = candidate_ll > INF ? INF : (int)candidate_ll;

            if (candidate < dist[nr][nc]) {
                dist[nr][nc] = candidate;
                if (!in_queue[nr][nc]) {
                    q_row[tail] = nr;
                    q_col[tail] = nc;
                    tail = (tail + 1) % total;
                    in_queue[nr][nc] = 1;
                    ++count;
                }
            }
        }
    }
}
