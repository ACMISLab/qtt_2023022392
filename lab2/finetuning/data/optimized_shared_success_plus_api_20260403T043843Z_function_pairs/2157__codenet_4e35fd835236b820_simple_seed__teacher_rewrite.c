/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2157
 * Dataset record id: teacher::codenet_4e35fd835236b820_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e35fd835236b820_simple_seed
 * split: train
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
int grid_walk_distance(const char *map, int cols, int start, int goal) {
    int cur = start;
    int dist = 0;
    int gx = goal % cols;
    while (cur != goal) {
        int cx = cur % cols;
        int step = (cx != gx) ? ((cx < gx) ? 1 : -1) : ((cur < goal) ? cols : -cols);
        cur += step;
        if (map[cur] == 'X') {
            return -1;
        }
        dist += 1;
    }
    return dist;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_walk_distance(const char *map, int cols, int start, int goal)
{
    if (start == goal) {
        return 0;
    }

    int gx = goal % cols;
    int sx = start % cols;

    int dx = gx - sx;
    int step_h = (dx < 0) ? -1 : 1;
    int horizontal_len = (dx < 0) ? -dx : dx;

    const uint8_t target = (uint8_t)'X';
    const uint8_t *base = (const uint8_t *)map;
    size_t vlmax = __riscv_vsetvlmax_e8m1();
    vuint8m1_t hit = __riscv_vmv_v_x_u8m1((uint8_t)0, vlmax);

    int cur = start;
    if (horizontal_len != 0) {
        int remaining = horizontal_len;
        const uint8_t *p = base + cur + step_h;
        const ptrdiff_t stride = (ptrdiff_t)step_h;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
            vuint8m1_t v = (stride == 1) ? __riscv_vle8_v_u8m1(p, vl)
                                         : __riscv_vlse8_v_u8m1(p, stride, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target, vl);
            hit = __riscv_vmerge_vxm_u8m1(hit, (uint8_t)1, m, vl);

            p += (ptrdiff_t)vl * stride;
            remaining -= (int)vl;
        }
        cur = start + step_h * horizontal_len;
    }

    int dist = horizontal_len;
    if (cur != goal) {
        int step_v = (cur < goal) ? cols : -cols;
        int diff = goal - cur;
        int vertical_len = diff / step_v;
        if (vertical_len < 0) vertical_len = -vertical_len;

        dist += vertical_len;
        int remaining = vertical_len;
        const uint8_t *p = base + cur + step_v;
        const ptrdiff_t stride = (ptrdiff_t)step_v;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
            vuint8m1_t v = __riscv_vlse8_v_u8m1(p, stride, vl);
            vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, target, vl);
            hit = __riscv_vmerge_vxm_u8m1(hit, (uint8_t)1, m, vl);

            p += (ptrdiff_t)vl * stride;
            remaining -= (int)vl;
        }
    }

    vbool8_t any_m = __riscv_vmsne_vx_u8m1_b8(hit, (uint8_t)0, vlmax);
    size_t any = __riscv_vcpop_m_b8(any_m, vlmax);
    return (any != 0) ? -1 : dist;
}
