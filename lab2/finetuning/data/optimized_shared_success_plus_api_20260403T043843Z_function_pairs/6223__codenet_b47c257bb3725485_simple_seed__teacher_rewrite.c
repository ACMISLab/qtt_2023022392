/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6223
 * Dataset record id: teacher::codenet_b47c257bb3725485_simple_seed::whitelist_strict_v1
 * sample_id: codenet_b47c257bb3725485_simple_seed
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
void apply_move_east(int *restrict map, int width, int *restrict pos_x, int pos_y, int p, int *restrict cnt) {
    int x = *pos_x;
    int c = *cnt;
    for (int i = 0; i < p; ++i) {
        x += 1;
        int idx = x * width + pos_y;
        int v = map[idx];
        int hit = (v == 1);
        map[idx] = hit ? 0 : v;
        c -= hit;
    }
    *pos_x = x;
    *cnt = c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_move_east(int *restrict map, int width, int *restrict pos_x, int pos_y, int p, int *restrict cnt)
{
    int x = *pos_x;
    int c = *cnt;

    if (p > 0 && width > 0) {
        const ptrdiff_t byte_stride = (ptrdiff_t)width * (ptrdiff_t)sizeof(int32_t);
        int32_t *ptr = (int32_t *)(map + (ptrdiff_t)(x + 1) * (ptrdiff_t)width + (ptrdiff_t)pos_y);

        const size_t pp = (size_t)p;
        const size_t vlmax = __riscv_vsetvl_e32m1(pp);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t i = 0;
        for (; i + vlmax <= pp; i += vlmax, ptr += (ptrdiff_t)vlmax * (ptrdiff_t)width) {
            vint32m1_t v = __riscv_vlse32_v_i32m1(ptr, byte_stride, vlmax);
            vbool32_t mhit = __riscv_vmseq_vx_i32m1_b32(v, 1, vlmax);

            vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(v, 0, mhit, vlmax);
            __riscv_vsse32_v_i32m1(ptr, byte_stride, vnew, vlmax);

            vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero, 1, mhit, vlmax);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vhit, vlmax);
        }

        if (i < pp) {
            const size_t vl = __riscv_vsetvl_e32m1(pp - i);
            vint32m1_t v = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);
            vbool32_t mhit = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);

            vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(v, 0, mhit, vl);
            __riscv_vsse32_v_i32m1(ptr, byte_stride, vnew, vl);

            vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero, 1, mhit, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vhit, vl);
        }

        const int hits = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax));
        c -= hits;
        x += p;
    } else {
        for (int i = 0; i < p; ++i) {
            x += 1;
            int idx = x * width + pos_y;
            int v = map[idx];
            int hit = (v == 1);
            map[idx] = hit ? 0 : v;
            c -= hit;
        }
    }

    *pos_x = x;
    *cnt = c;
}
