/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7167
 * Dataset record id: teacher::codenet_ffdea9742f46f388_simple_seed::grounded_direct_v1
 * sample_id: codenet_ffdea9742f46f388_simple_seed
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
int move(int dir, int dd, int pos[2], const int *delta, int *map, int cols) {
    int sx = pos[0];
    int sy = pos[1];
    int stepx = delta[dir * 2];
    int stepy = delta[dir * 2 + 1];
    int collected = 0;
    for (int i = 1; i <= dd; ++i) {
        int x = sx + i * stepx;
        int y = sy + i * stepy;
        int idx = x * cols + y;
        int v = map[idx];
        int hit = (v == 1);
        map[idx] = v - hit;
        collected += hit;
    }
    pos[0] = sx + dd * stepx;
    pos[1] = sy + dd * stepy;
    return collected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int move(int dir, int dd, int pos[2], const int *delta, int *map, int cols)
{
    int sx = pos[0];
    int sy = pos[1];
    int stepx = delta[dir * 2];
    int stepy = delta[dir * 2 + 1];

    int collected = 0;

    if (dd > 0) {
        int base_idx0 = sx * cols + sy;
        int stride = stepx * cols + stepy;

        int32_t *p = (int32_t *)(map + base_idx0 + stride);
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int remaining = dd;
        while (remaining >= (int)vlmax) {
            vint32m1_t v = (stride == 1) ? __riscv_vle32_v_i32m1(p, vlmax)
                                         : __riscv_vlse32_v_i32m1(p, byte_stride, vlmax);

            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);
            vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vlmax);

            vint32m1_t vdec = __riscv_vsub_vx_i32m1_m(m, v, 1, vlmax);
            if (stride == 1) {
                __riscv_vse32_v_i32m1(p, vdec, vlmax);
                p += (ptrdiff_t)vlmax;
            } else {
                __riscv_vsse32_v_i32m1(p, byte_stride, vdec, vlmax);
                p = (int32_t *)((char *)p + (ptrdiff_t)vlmax * byte_stride);
            }

            remaining -= (int)vlmax;
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        collected = __riscv_vmv_x_s_i32m1_i32(vsum);

        for (int i = 0; i < remaining; ++i) {
            int32_t v = *p;
            int32_t hit = (v == 1);
            *p = v - hit;
            collected += (int)hit;
            p = (stride == 1) ? (p + 1) : (int32_t *)((char *)p + byte_stride);
        }
    }

    pos[0] = sx + dd * stepx;
    pos[1] = sy + dd * stepy;
    return collected;
}
