/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6588
 * Dataset record id: teacher::codenet_1ab065aa2d0958d6_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1ab065aa2d0958d6_variant_b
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
int component_block_accumulate(int h, int w, const char map[h][w], const int src[h][w], int dst[h][w], int sx, int sy)
{
    if (h <= 0 || w <= 0 || sx < 0 || sx >= h || sy < 0 || sy >= w) {
        return 0;
    }

    unsigned char seen[h][w];
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            seen[i][j] = 0;
        }
    }

    int qx[h * w];
    int qy[h * w];
    int head = 0;
    int tail = 0;
    int count = 0;
    char target = map[sx][sy];

    seen[sx][sy] = 1;
    qx[tail] = sx;
    qy[tail] = sy;
    ++tail;

    while (head < tail) {
        int x = qx[head];
        int y = qy[head];
        ++head;
        ++count;

        int cross = src[x][y];
        if (x > 0) cross += src[x - 1][y];
        if (x + 1 < h) cross += src[x + 1][y];
        if (y > 0) cross += src[x][y - 1];
        if (y + 1 < w) cross += src[x][y + 1];

        int bx0 = (x > 0) ? (x - 1) : x;
        int by0 = (y > 0) ? (y - 1) : y;
        int block = 0;
        for (int bi = bx0; bi <= x && bi < h; ++bi) {
            for (int bj = by0; bj <= y && bj < w; ++bj) {
                block += src[bi][bj];
            }
        }

        dst[x][y] = cross + block;

        for (int dir = 0; dir < 4; ++dir) {
            int nx = x;
            int ny = y;
            if (dir == 0) nx = x - 1;
            else if (dir == 1) nx = x + 1;
            else if (dir == 2) ny = y - 1;
            else ny = y + 1;

            if (nx >= 0 && nx < h && ny >= 0 && ny < w &&
                !seen[nx][ny] && map[nx][ny] == target) {
                seen[nx][ny] = 1;
                qx[tail] = nx;
                qy[tail] = ny;
                ++tail;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int component_block_accumulate(int h, int w, const char map[h][w], const int src[h][w], int dst[h][w], int sx, int sy)
{
    if (h <= 0 || w <= 0 || sx < 0 || sx >= h || sy < 0 || sy >= w) {
        return 0;
    }

    unsigned char seen[h][w];
    {
        size_t n = (size_t)h * (size_t)w;
        unsigned char *p = &seen[0][0];
        size_t idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e8m8(n - idx);
            vuint8m8_t z = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8(p + idx, z, vl);
            idx += vl;
        }
    }

    int qx[h * w];
    int qy[h * w];
    int head = 0;
    int tail = 0;
    int count = 0;
    char target = map[sx][sy];

    seen[sx][sy] = 1;
    qx[tail] = sx;
    qy[tail] = sy;
    ++tail;

    while (head < tail) {
        int x = qx[head];
        int y = qy[head];
        ++head;
        ++count;

        const int *src_row = src[x];
        int cross = src_row[y];
        if (x > 0) cross += src[x - 1][y];
        if (x + 1 < h) cross += src[x + 1][y];
        if (y > 0) cross += src_row[y - 1];
        if (y + 1 < w) cross += src_row[y + 1];

        int bx0 = (x > 0) ? (x - 1) : x;
        int by0 = (y > 0) ? (y - 1) : y;
        int block = 0;
        for (int bi = bx0; bi <= x; ++bi) {
            const int *row = src[bi];
            block += row[by0];
            if (by0 < y) {
                block += row[y];
            }
        }

        dst[x][y] = cross + block;

        for (int dir = 0; dir < 4; ++dir) {
            int nx = x;
            int ny = y;
            if (dir == 0) nx = x - 1;
            else if (dir == 1) nx = x + 1;
            else if (dir == 2) ny = y - 1;
            else ny = y + 1;

            if (nx >= 0 && nx < h && ny >= 0 && ny < w &&
                !seen[nx][ny] && map[nx][ny] == target) {
                seen[nx][ny] = 1;
                qx[tail] = nx;
                qy[tail] = ny;
                ++tail;
            }
        }
    }

    return count;
}
