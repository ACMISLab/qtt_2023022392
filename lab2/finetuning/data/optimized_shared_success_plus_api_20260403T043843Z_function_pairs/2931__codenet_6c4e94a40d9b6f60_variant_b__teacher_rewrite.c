/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2931
 * Dataset record id: teacher::codenet_6c4e94a40d9b6f60_variant_b::grounded_direct_v1
 * sample_id: codenet_6c4e94a40d9b6f60_variant_b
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
int build_region_block_heat(int n, int m, const char grid[n][m], int sr, int sc, char key, int heat[n][m]) {
    int r, c;

    for (r = 0; r < n; ++r) {
        for (c = 0; c < m; ++c) {
            heat[r][c] = 0;
        }
    }

    if (n <= 0 || m <= 0) {
        return 0;
    }
    if (sr < 0 || sr >= n || sc < 0 || sc >= m || grid[sr][sc] != key) {
        return 0;
    }

    unsigned char seen[n][m];
    for (r = 0; r < n; ++r) {
        for (c = 0; c < m; ++c) {
            seen[r][c] = 0;
        }
    }

    int qr[n * m];
    int qc[n * m];
    int head = 0;
    int tail = 0;
    int area = 0;
    const int dr[4] = {-1, 1, 0, 0};
    const int dc[4] = {0, 0, -1, 1};

    seen[sr][sc] = 1;
    qr[tail] = sr;
    qc[tail] = sc;
    ++tail;

    while (head < tail) {
        int cr = qr[head];
        int cc = qc[head];
        int k;

        ++head;
        ++area;

        for (k = 0; k < 4; ++k) {
            int nr = cr + dr[k];
            int nc = cc + dc[k];
            if (nr < 0 || nr >= n || nc < 0 || nc >= m) {
                continue;
            }
            if (grid[nr][nc] == key) {
                heat[cr][cc] += 1;
                if (!seen[nr][nc]) {
                    seen[nr][nc] = 1;
                    qr[tail] = nr;
                    qc[tail] = nc;
                    ++tail;
                }
            }
        }
    }

    for (r = 0; r + 1 < n; ++r) {
        for (c = 0; c + 1 < m; ++c) {
            int block = seen[r][c] + seen[r + 1][c] + seen[r][c + 1] + seen[r + 1][c + 1];
            if (block >= 3) {
                if (seen[r][c]) heat[r][c] += block;
                if (seen[r + 1][c]) heat[r + 1][c] += block;
                if (seen[r][c + 1]) heat[r][c + 1] += block;
                if (seen[r + 1][c + 1]) heat[r + 1][c + 1] += block;
            }
        }
    }

    return area;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_region_block_heat(int n, int m, const char grid[n][m], int sr, int sc, char key, int heat[n][m])
{
    int r, c;

    for (r = 0; r < n; ++r) {
        c = 0;
        while (c < m) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&heat[r][c], z, vl);
            c += (int)vl;
        }
    }

    if (n <= 0 || m <= 0) {
        return 0;
    }
    if (sr < 0 || sr >= n || sc < 0 || sc >= m || grid[sr][sc] != key) {
        return 0;
    }

    int seen[n][m];
    for (r = 0; r < n; ++r) {
        c = 0;
        while (c < m) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&seen[r][c], z, vl);
            c += (int)vl;
        }
    }

    int qr[n * m];
    int qc[n * m];
    int head = 0;
    int tail = 0;
    int area = 0;
    const int dr[4] = {-1, 1, 0, 0};
    const int dc[4] = {0, 0, -1, 1};

    seen[sr][sc] = 1;
    qr[tail] = sr;
    qc[tail] = sc;
    ++tail;

    while (head < tail) {
        int cr = qr[head];
        int cc = qc[head];
        int k;

        ++head;
        ++area;

        for (k = 0; k < 4; ++k) {
            int nr = cr + dr[k];
            int nc = cc + dc[k];
            if (nr < 0 || nr >= n || nc < 0 || nc >= m) {
                continue;
            }
            if (grid[nr][nc] == key) {
                heat[cr][cc] += 1;
                if (!seen[nr][nc]) {
                    seen[nr][nc] = 1;
                    qr[tail] = nr;
                    qc[tail] = nc;
                    ++tail;
                }
            }
        }
    }

    if (n > 1 && m > 1) {
        for (r = 0; r + 1 < n; ++r) {
            c = 0;
            while (c + 1 < m) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((m - 1) - c));
                vint32m1_t s00 = __riscv_vle32_v_i32m1(&seen[r][c], vl);
                vint32m1_t s10 = __riscv_vle32_v_i32m1(&seen[r + 1][c], vl);
                vint32m1_t s01 = __riscv_vle32_v_i32m1(&seen[r][c + 1], vl);
                vint32m1_t s11 = __riscv_vle32_v_i32m1(&seen[r + 1][c + 1], vl);
                vint32m1_t t0 = __riscv_vadd_vv_i32m1(s00, s10, vl);
                vint32m1_t t1 = __riscv_vadd_vv_i32m1(s01, s11, vl);
                vint32m1_t blk = __riscv_vadd_vv_i32m1(t0, t1, vl);

                vbool32_t mblk = __riscv_vmsge_vx_i32m1_b32(blk, 3, vl);

                vbool32_t m00 = __riscv_vmsne_vx_i32m1_b32(s00, 0, vl);
                m00 = __riscv_vmand_mm_b32(mblk, m00, vl);
                vint32m1_t h00 = __riscv_vle32_v_i32m1(&heat[r][c], vl);
                h00 = __riscv_vadd_vv_i32m1_m(m00, h00, blk, vl);
                __riscv_vse32_v_i32m1(&heat[r][c], h00, vl);

                vbool32_t m01 = __riscv_vmsne_vx_i32m1_b32(s01, 0, vl);
                m01 = __riscv_vmand_mm_b32(mblk, m01, vl);
                vint32m1_t h01 = __riscv_vle32_v_i32m1(&heat[r][c + 1], vl);
                h01 = __riscv_vadd_vv_i32m1_m(m01, h01, blk, vl);
                __riscv_vse32_v_i32m1(&heat[r][c + 1], h01, vl);

                vbool32_t m10 = __riscv_vmsne_vx_i32m1_b32(s10, 0, vl);
                m10 = __riscv_vmand_mm_b32(mblk, m10, vl);
                vint32m1_t h10 = __riscv_vle32_v_i32m1(&heat[r + 1][c], vl);
                h10 = __riscv_vadd_vv_i32m1_m(m10, h10, blk, vl);
                __riscv_vse32_v_i32m1(&heat[r + 1][c], h10, vl);

                vbool32_t m11 = __riscv_vmsne_vx_i32m1_b32(s11, 0, vl);
                m11 = __riscv_vmand_mm_b32(mblk, m11, vl);
                vint32m1_t h11 = __riscv_vle32_v_i32m1(&heat[r + 1][c + 1], vl);
                h11 = __riscv_vadd_vv_i32m1_m(m11, h11, blk, vl);
                __riscv_vse32_v_i32m1(&heat[r + 1][c + 1], h11, vl);

                c += (int)vl;
            }
        }
    }

    return area;
}
