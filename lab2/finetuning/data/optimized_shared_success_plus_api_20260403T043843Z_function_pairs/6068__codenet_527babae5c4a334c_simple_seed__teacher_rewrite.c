/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6068
 * Dataset record id: teacher::codenet_527babae5c4a334c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_527babae5c4a334c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
void dfs(int x, int y, int n, int m, char *restrict mp) {
    if (x >= 0 && x < m && y >= 0 && y < n) {
        mp[x * n + y] = '0';
        for (int k = 0; k < 9; ++k) {
            int dx = k / 3 - 1;
            int dy = k % 3 - 1;
            int ax = x + dx;
            int ay = y + dy;
            int in = (ax >= 0 && ax < m && ay >= 0 && ay < n);
            int idx = in ? (ax * n + ay) : 0;
            char v = mp[idx];
            mp[idx] = (in && v == '1') ? '0' : v;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs(int x, int y, int n, int m, char *restrict mp)
{
    if (x < 0 || x >= m || y < 0 || y >= n) {
        return;
    }

    uint8_t *p = (uint8_t *)mp;
    p[x * n + y] = (uint8_t)'0';

    int start = y - 1;
    if (start < 0) {
        start = 0;
    }
    int end = y + 1;
    if (end >= n) {
        end = n - 1;
    }
    size_t len = (size_t)(end - start + 1);

    size_t vl = __riscv_vsetvl_e8m1(len);
    vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);

    for (int ax = x - 1; ax <= x + 1; ++ax) {
        if (ax < 0 || ax >= m) {
            continue;
        }
        uint8_t *row = p + (ax * n + start);
        vuint8m1_t v = __riscv_vle8_v_u8m1(row, vl);
        vbool8_t mask = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'1', vl);
        __riscv_vse8_v_u8m1_m(mask, row, vzero, vl);
    }
}
