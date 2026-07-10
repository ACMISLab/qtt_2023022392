/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5733
 * Dataset record id: teacher::codenet_eb781a06a2378aca_simple_seed::grounded_direct_v1
 * sample_id: codenet_eb781a06a2378aca_simple_seed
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
int simple_path_steps(const char *map, int rows, int cols, int start, int end) {
    int x = start / cols;
    int y = start % cols;
    int ex = end / cols;
    int ey = end % cols;
    int steps = 0;
    while (x != ex || y != ey) {
        int idx = x * cols + y;
        if (map[idx] == 'X') return -1;
        x += (x < ex) - (x > ex);
        y += (x == ex) * ((y < ey) - (y > ey));
        steps++;
    }
    return map[end] == 'X' ? -1 : steps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_path_steps(const char *map, int rows, int cols, int start, int end) {
    (void)rows;

    int x = start / cols;
    int y = start % cols;
    int ex = end / cols;
    int ey = end % cols;

    int vdiff = ex - x;
    int hdiff = ey - y;
    int dx = (vdiff > 0) - (vdiff < 0);
    int dy = (hdiff > 0) - (hdiff < 0);

    int vsteps = (vdiff >= 0) ? vdiff : -vdiff;
    int hsteps = (hdiff >= 0) ? hdiff : -hdiff;
    int steps = (vsteps == 0 || hsteps == 0) ? (vsteps + hsteps) : (vsteps + hsteps - 1);

    size_t vlmax = __riscv_vsetvlmax_e8m1();
    vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vlmax);
    vuint8m1_t vacc = vzero;

    if (vsteps > 0) {
        const uint8_t *p = (const uint8_t *)(map + (ptrdiff_t)x * (ptrdiff_t)cols + y);
        ptrdiff_t stride = (ptrdiff_t)dx * (ptrdiff_t)cols;
        size_t remaining = (size_t)vsteps;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t v = __riscv_vlse8_v_u8m1(p, stride, vl);
            vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'X', vl);
            vuint8m1_t vf = __riscv_vmerge_vxm_u8m1(vzero, 1, mx, vl);
            vacc = __riscv_vor_vv_u8m1_tu(vacc, vacc, vf, vl);
            p += (ptrdiff_t)vl * stride;
            remaining -= vl;
        }
    }

    if (hsteps > 0) {
        int hy = (vsteps > 0) ? (y + dy) : y;
        int hlen = (vsteps > 0) ? (hsteps - 1) : hsteps;
        if (hlen > 0) {
            const uint8_t *p = (const uint8_t *)(map + (ptrdiff_t)ex * (ptrdiff_t)cols + hy);
            ptrdiff_t stride = (ptrdiff_t)dy;
            size_t remaining = (size_t)hlen;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t v = __riscv_vlse8_v_u8m1(p, stride, vl);
                vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'X', vl);
                vuint8m1_t vf = __riscv_vmerge_vxm_u8m1(vzero, 1, mx, vl);
                vacc = __riscv_vor_vv_u8m1_tu(vacc, vacc, vf, vl);
                p += (ptrdiff_t)vl * stride;
                remaining -= vl;
            }
        }
    }

    vuint8m1_t vred = __riscv_vredor_vs_u8m1_u8m1(vacc, vzero, vlmax);
    uint8_t any = __riscv_vmv_x_s_u8m1_u8(vred);
    if (any != 0) return -1;
    return (map[end] == 'X') ? -1 : steps;
}
