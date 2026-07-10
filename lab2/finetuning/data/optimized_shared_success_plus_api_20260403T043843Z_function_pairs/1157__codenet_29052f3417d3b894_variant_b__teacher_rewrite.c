/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1157
 * Dataset record id: teacher::codenet_29052f3417d3b894_variant_b::grounded_direct_v1
 * sample_id: codenet_29052f3417d3b894_variant_b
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
int shortest_local_density_path(
    int rows,
    int cols,
    const int field[rows][cols],
    int start_r,
    int start_c,
    int target_r,
    int target_c,
    int density_limit,
    int dist[rows][cols])
{
    if (rows <= 0 || cols <= 0) return -1;
    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) return -1;
    if (target_r < 0 || target_r >= rows || target_c < 0 || target_c >= cols) return -1;
    if (field[start_r][start_c] < 0 || field[target_r][target_c] < 0) return -1;

    int max_nodes = rows * cols;
    int inf = max_nodes + 1;
    int qr[max_nodes];
    int qc[max_nodes];
    int head = 0;
    int tail = 0;

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            dist[r][c] = inf;
            c++;
        }
        r++;
    }

    dist[start_r][start_c] = 0;
    qr[tail] = start_r;
    qc[tail] = start_c;
    tail++;

    const int dr[4] = {-1, 1, 0, 0};
    const int dc[4] = {0, 0, -1, 1};

    while (head < tail) {
        int cr = qr[head];
        int cc = qc[head];
        head++;

        if (cr == target_r && cc == target_c) {
            break;
        }

        int k = 0;
        while (k < 4) {
            int nr = cr + dr[k];
            int nc = cc + dc[k];
            k++;

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (field[nr][nc] < 0) {
                continue;
            }

            int neighborhood_sum = 0;
            int rr = nr - 1;
            while (rr <= nr + 1) {
                int cc2 = nc - 1;
                while (cc2 <= nc + 1) {
                    if (rr >= 0 && rr < rows && cc2 >= 0 && cc2 < cols && field[rr][cc2] >= 0) {
                        neighborhood_sum += field[rr][cc2];
                    }
                    cc2++;
                }
                rr++;
            }

            if (neighborhood_sum > density_limit) {
                continue;
            }

            if (dist[nr][nc] > dist[cr][cc] + 1) {
                dist[nr][nc] = dist[cr][cc] + 1;
                qr[tail] = nr;
                qc[tail] = nc;
                tail++;
            }
        }
    }

    if (dist[target_r][target_c] == inf) {
        return -1;
    }
    return dist[target_r][target_c];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shortest_local_density_path(int rows, int cols, const int field[rows][cols], int start_r, int start_c, int target_r, int target_c, int density_limit, int dist[rows][cols])
{
    if (rows <= 0 || cols <= 0) return -1;
    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) return -1;
    if (target_r < 0 || target_r >= rows || target_c < 0 || target_c >= cols) return -1;
    if (field[start_r][start_c] < 0 || field[target_r][target_c] < 0) return -1;

    int max_nodes = rows * cols;
    int inf = max_nodes + 1;
    int qr[max_nodes];
    int qc[max_nodes];
    int head = 0;
    int tail = 0;

    int total_elems = rows * cols;
    int *distp = &dist[0][0];
    int idx = 0;
    while (idx < total_elems) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_elems - idx));
        vint32m1_t v_inf = __riscv_vmv_v_x_i32m1(inf, vl);
        __riscv_vse32_v_i32m1(distp + idx, v_inf, vl);
        idx += (int)vl;
    }

    dist[start_r][start_c] = 0;
    qr[tail] = start_r;
    qc[tail] = start_c;
    tail++;

    const int dr[4] = {-1, 1, 0, 0};
    const int dc[4] = {0, 0, -1, 1};

    while (head < tail) {
        int cr = qr[head];
        int cc = qc[head];
        head++;

        if (cr == target_r && cc == target_c) {
            break;
        }

        int k = 0;
        while (k < 4) {
            int nr = cr + dr[k];
            int nc = cc + dc[k];
            k++;

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }
            if (field[nr][nc] < 0) {
                continue;
            }

            int neighborhood_sum = 0;
            int rr = nr - 1;
            while (rr <= nr + 1) {
                int cc2 = nc - 1;
                while (cc2 <= nc + 1) {
                    if (rr >= 0 && rr < rows && cc2 >= 0 && cc2 < cols && field[rr][cc2] >= 0) {
                        neighborhood_sum += field[rr][cc2];
                    }
                    cc2++;
                }
                rr++;
            }

            if (neighborhood_sum > density_limit) {
                continue;
            }

            if (dist[nr][nc] > dist[cr][cc] + 1) {
                dist[nr][nc] = dist[cr][cc] + 1;
                qr[tail] = nr;
                qc[tail] = nc;
                tail++;
            }
        }
    }

    if (dist[target_r][target_c] == inf) {
        return -1;
    }
    return dist[target_r][target_c];
}
