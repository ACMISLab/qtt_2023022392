/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7140
 * Dataset record id: teacher::codenet_e64a9bbda6a85a35_simple_seed::grounded_direct_v1
 * sample_id: codenet_e64a9bbda6a85a35_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int shift_zero_up(int y, int x, int cols, int row[restrict static 1][cols])
{
    if (row[y][x] != 0) {
        return 0;
    }

    int flag = 0;
    for (int i = y; i > 0; --i) {
        int v = row[i - 1][x];
        flag |= (v != 0);
        row[i][x] = v;
    }
    row[0][x] = 0;

    return flag == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shift_zero_up(int y, int x, int cols, int row[restrict static 1][cols])
{
    if (row[y][x] != 0) {
        return 0;
    }

    int32_t *base = (int32_t *)&row[0][x];
    ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t acc_or = vzero;

    int idx = y;
    while (idx > 0) {
        size_t cnt = (size_t)idx;
        if (cnt > vl) cnt = vl;

        int start = idx - (int)cnt;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)cnt, vl);

        const int32_t *src = (const int32_t *)((const char *)base + (ptrdiff_t)start * stride);
        int32_t *dst = (int32_t *)((char *)base + (ptrdiff_t)(start + 1) * stride);

        vint32m1_t vraw = __riscv_vlse32_v_i32m1_m(m, src, stride, vl);
        vint32m1_t v = __riscv_vmerge_vvm_i32m1(vzero, vraw, m, vl);
        __riscv_vsse32_v_i32m1_m(m, dst, stride, v, vl);
        acc_or = __riscv_vor_vv_i32m1(acc_or, v, vl);

        idx = start;
    }

    row[0][x] = 0;

    vint32m1_t red = __riscv_vredor_vs_i32m1_i32m1(acc_or, vzero, vl);
    int any = __riscv_vmv_x_s_i32m1_i32(red);
    return any == 0;
}
