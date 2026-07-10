/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6010
 * Dataset record id: teacher::codenet_29afbffd77a04f97_simple_seed::whitelist_strict_v1
 * sample_id: codenet_29afbffd77a04f97_simple_seed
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
int accumulate_distance(int n, int sx, int sy, const int *map) {
    int result = 0;
    for (int i = 1; i <= n; ++i) {
        int gx = map[(i - 1) * 2];
        int gy = map[(i - 1) * 2 + 1];
        int dx = gx - sx;
        int dy = gy - sy;
        dx = dx < 0 ? -dx : dx;
        dy = dy < 0 ? -dy : dy;
        result += dx + dy;
        sx = gx;
        sy = gy;
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_distance(int n, int sx, int sy, const int *map)
{
    if (n <= 0) {
        return 0;
    }

    const ptrdiff_t map_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int prev_x = sx;
    int prev_y = sy;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *base = (const int32_t *)map + (ptrdiff_t)2 * (ptrdiff_t)i;
        const vint32m1_t vgx = __riscv_vlse32_v_i32m1(base, map_stride, vl);
        const vint32m1_t vgy = __riscv_vlse32_v_i32m1(base + 1, map_stride, vl);

        const vint32m1_t vgx_prev = __riscv_vslide1up_vx_i32m1(vgx, (int32_t)prev_x, vl);
        const vint32m1_t vgy_prev = __riscv_vslide1up_vx_i32m1(vgy, (int32_t)prev_y, vl);

        const vint32m1_t vdx = __riscv_vsub_vv_i32m1(vgx, vgx_prev, vl);
        const vint32m1_t vdy = __riscv_vsub_vv_i32m1(vgy, vgy_prev, vl);

        const vint32m1_t vdx_neg = __riscv_vmul_vx_i32m1(vdx, (int32_t)-1, vl);
        const vint32m1_t vdy_neg = __riscv_vmul_vx_i32m1(vdy, (int32_t)-1, vl);
        const vint32m1_t vdx_abs = __riscv_vmax_vv_i32m1(vdx, vdx_neg, vl);
        const vint32m1_t vdy_abs = __riscv_vmax_vv_i32m1(vdy, vdy_neg, vl);

        const vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdx_abs, vdy_abs, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);

        const int last_x = map[((i + (int)vl) - 1) * 2];
        const int last_y = map[((i + (int)vl) - 1) * 2 + 1];
        prev_x = last_x;
        prev_y = last_y;

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
