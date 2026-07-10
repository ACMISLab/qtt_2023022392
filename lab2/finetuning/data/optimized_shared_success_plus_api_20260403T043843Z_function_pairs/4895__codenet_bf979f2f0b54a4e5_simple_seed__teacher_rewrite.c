/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4895
 * Dataset record id: teacher::codenet_bf979f2f0b54a4e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_bf979f2f0b54a4e5_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int shortest_path_simple(const char *maz, int r, int c, int beg, int goal) {
    int depth = 0;
    int cur = beg;
    int total = r * c;
    while (cur != goal && depth < total) {
        if (cur < 0 || cur >= total || maz[cur] == 'X') return -1;
        if (cur < goal) cur++;
        else cur--;
        depth++;
    }
    if (cur >= 0 && cur < total && maz[cur] != 'X') return depth;
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shortest_path_simple(const char *maz, int r, int c, int beg, int goal)
{
    int depth = 0;
    int cur = beg;
    int total = r * c;
    const uint8_t wall = (uint8_t)'X';

    if (cur == goal) {
        if (cur >= 0 && cur < total && maz[cur] != 'X') return 0;
        return -1;
    }

    int step = (cur < goal) ? 1 : -1;

    while (cur != goal && depth < total) {
        if (cur < 0 || cur >= total) return -1;

        int dist = (step == 1) ? (goal - cur) : (cur - goal);
        if (dist <= 0) break;

        int remaining = total - depth;
        int inbounds = (step == 1) ? (total - cur) : (cur + 1);

        int n = dist;
        if (n > remaining) n = remaining;
        if (n > inbounds) n = inbounds;
        if (n <= 0) break;

        if (step == 1) {
            const uint8_t *p = (const uint8_t *)maz + cur;
            int i = 0;
            while (i < n) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
                vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, wall, vl);
                long first = __riscv_vfirst_m_b8(m, vl);
                if (first >= 0) return -1;
                i += (int)vl;
            }
        } else {
            const uint8_t *p = (const uint8_t *)maz + (cur - (n - 1));
            int i = 0;
            while (i < n) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
                vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
                vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, wall, vl);
                long first = __riscv_vfirst_m_b8(m, vl);
                if (first >= 0) return -1;
                i += (int)vl;
            }
        }

        cur += step * n;
        depth += n;

        if (cur < 0 || cur >= total) return -1;
    }

    if (cur >= 0 && cur < total && maz[cur] != 'X') return depth;
    return -1;
}
