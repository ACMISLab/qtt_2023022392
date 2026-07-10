/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6913
 * Dataset record id: teacher::codenet_7fd6b1da03179adb_simple_seed::grounded_direct_v1
 * sample_id: codenet_7fd6b1da03179adb_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int simple_grid_step_distance(const char *a, int n, int m, int start, int target) {
    int sx = start / m;
    int sy = start % m;
    int tx = target / m;
    int ty = target % m;
    int steps = 0;
    for (; sx != tx || sy != ty; ++steps) {
        int nx = sx;
        int ny = sy;
        if (sx < tx) nx = sx + 1;
        else if (sx > tx) nx = sx - 1;
        else if (sy < ty) ny = sy + 1;
        else ny = sy - 1;
        if (a[nx * m + ny] == 'X') return -1;
        sx = nx;
        sy = ny;
    }
    return steps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_grid_step_distance(const char *a, int n, int m, int start, int target)
{
    (void)n;

    int sx = start / m;
    int sy = start % m;
    int tx = target / m;
    int ty = target % m;

    int distx = (sx < tx) ? (tx - sx) : (sx - tx);
    int disty = (sy < ty) ? (ty - sy) : (sy - ty);
    int steps = distx + disty;

    if (steps == 0) return 0;

    if (sx != tx) {
        int dx = (sx < tx) ? 1 : -1;
        int remaining = distx;
        long stride = (long)dx * (long)m;
        const uint8_t *p = (const uint8_t *)a + (long)(sx + dx) * (long)m + (long)sy;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
            vuint8m8_t v = __riscv_vlse8_v_u8m8(p, stride, vl);
            vbool1_t mX = __riscv_vmseq_vx_u8m8_b1(v, (uint8_t)'X', vl);
            long found = __riscv_vfirst_m_b1(mX, vl);
            if (found >= 0) return -1;
            p = (const uint8_t *)((const char *)p + stride * (long)vl);

            remaining -= (int)vl;
        }
    }

    if (sy != ty) {
        int dy = (sy < ty) ? 1 : -1;
        int remaining = disty;
        long stride = (long)dy;
        const uint8_t *p = (const uint8_t *)a + (long)tx * (long)m + (long)(sy + dy);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
            vuint8m8_t v = __riscv_vlse8_v_u8m8(p, stride, vl);
            vbool1_t mX = __riscv_vmseq_vx_u8m8_b1(v, (uint8_t)'X', vl);
            long found = __riscv_vfirst_m_b1(mX, vl);
            if (found >= 0) return -1;
            p = (const uint8_t *)((const char *)p + stride * (long)vl);

            remaining -= (int)vl;
        }
    }

    return steps;
}
