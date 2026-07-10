/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1066
 * Dataset record id: teacher::codenet_25a00efb7bd1b67c_variant_b::grounded_direct_v1
 * sample_id: codenet_25a00efb7bd1b67c_variant_b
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
int accumulate_component_neighborhood(int h, int w, const int ma[h][w], int vis[h][w], int sx, int sy, int target)
{
    const int dx[4] = {-1, 1, 0, 0};
    const int dy[4] = {0, 0, -1, 1};
    int total = 0;
    int head = 0, tail = 0;
    int qx[h * w];
    int qy[h * w];
    int i;

    if (h <= 0 || w <= 0) return 0;
    if (sx < 0 || sx >= h || sy < 0 || sy >= w) return 0;
    if (vis[sx][sy] || ma[sx][sy] != target) return 0;

    vis[sx][sy] = 1;
    qx[tail] = sx;
    qy[tail] = sy;
    tail++;

    while (head < tail) {
        int x = qx[head];
        int y = qy[head];
        int local_sum = 0;
        int rx, ry;
        head++;

        for (rx = x - 1; rx <= x + 1; rx++) {
            if (rx < 0 || rx >= h) continue;
            for (ry = y - 1; ry <= y + 1; ry++) {
                if (ry < 0 || ry >= w) continue;
                local_sum += ma[rx][ry];
            }
        }
        total += local_sum;

        for (i = 0; i < 4; i++) {
            int nx = x + dx[i];
            int ny = y + dy[i];
            if (nx >= 0 && nx < h && ny >= 0 && ny < w &&
                !vis[nx][ny] && ma[nx][ny] == target) {
                vis[nx][ny] = 1;
                qx[tail] = nx;
                qy[tail] = ny;
                tail++;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_component_neighborhood(int h, int w, const int ma[h][w], int vis[h][w], int sx, int sy, int target)
{
    if (h <= 0 || w <= 0) return 0;
    if (sx < 0 || sx >= h || sy < 0 || sy >= w) return 0;
    if (vis[sx][sy] || ma[sx][sy] != target) return 0;

    const int dx[4] = {-1, 1, 0, 0};
    const int dy[4] = {0, 0, -1, 1};
    int total = 0;
    int head = 0, tail = 0;
    int qx[h * w];
    int qy[h * w];

    vis[sx][sy] = 1;
    qx[tail] = sx;
    qy[tail] = sy;
    tail++;

    while (head < tail) {
        int x = qx[head];
        int y = qy[head];
        int row_lo = x - 1;
        int row_hi = x + 1;
        int col_lo = y - 1;
        int col_hi = y + 1;
        int i;

        if (row_lo < 0) row_lo = 0;
        if (row_hi >= h) row_hi = h - 1;
        if (col_lo < 0) col_lo = 0;
        if (col_hi >= w) col_hi = w - 1;

        head++;

        {
            int cols = col_hi - col_lo + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)cols);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rx = row_lo; rx <= row_hi; rx++) {
                const int *ptr = &ma[rx][col_lo];
                vint32m1_t v = __riscv_vle32_v_i32m1(ptr, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            }

            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, zero, vl);
            int local_sum = 0;
            __riscv_vse32_v_i32m1(&local_sum, red, 1);
            total += local_sum;
        }

        for (i = 0; i < 4; i++) {
            int nx = x + dx[i];
            int ny = y + dy[i];
            if (nx >= 0 && nx < h && ny >= 0 && ny < w &&
                !vis[nx][ny] && ma[nx][ny] == target) {
                vis[nx][ny] = 1;
                qx[tail] = nx;
                qy[tail] = ny;
                tail++;
            }
        }
    }

    return total;
}
