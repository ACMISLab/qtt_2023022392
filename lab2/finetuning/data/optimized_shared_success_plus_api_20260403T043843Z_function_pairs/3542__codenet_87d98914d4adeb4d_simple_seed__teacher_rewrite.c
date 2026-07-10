/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3542
 * Dataset record id: teacher::codenet_87d98914d4adeb4d_simple_seed::grounded_direct_v1
 * sample_id: codenet_87d98914d4adeb4d_simple_seed
 * split: train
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
void apply_gravity_5cols(int h, int m[restrict static 1][5]) {
    for (int x = 0; x < 5; ++x) {
        int fa = 0;
        for (int y = h - 1; y >= 0; --y) {
            int v = m[y][x];
            if (v == 0) {
                ++fa;
            }
            if (v != 0 && fa > 0) {
                int tmp = m[y + fa][x];
                m[y + fa][x] = v;
                m[y][x] = tmp;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_gravity_5cols(int h, int m[restrict static 1][5])
{
    if (h <= 0) return;

    const size_t vl = __riscv_vsetvl_e32m2(5);
    const vuint32m2_t vid = __riscv_vid_v_u32m2(vl);
    const vint32m2_t vzero = __riscv_vmv_v_x_i32m2(0, vl);

    int32_t *const base = (int32_t *)&m[0][0];
    vint32m2_t dstv = __riscv_vmv_v_x_i32m2(h - 1, vl);

    for (int y = h - 1; y >= 0; --y) {
        int32_t *rowp = (int32_t *)&m[y][0];
        vint32m2_t vrow = __riscv_vle32_v_i32m2(rowp, vl);
        vbool16_t mnz = __riscv_vmsne_vx_i32m2_b16(vrow, 0, vl);

        vuint32m2_t dstu = __riscv_vreinterpret_v_i32m2_u32m2(dstv);
        vuint32m2_t dest = __riscv_vmul_vx_u32m2(dstu, 5u, vl);
        dest = __riscv_vadd_vv_u32m2(dest, vid, vl);
        vuint32m2_t off = __riscv_vsll_vx_u32m2(dest, 2u, vl);
        __riscv_vsuxei32_v_i32m2_m(mnz, base, off, vrow, vl);

        vint32m2_t vy = __riscv_vmv_v_x_i32m2(y, vl);
        vbool16_t mdst_ne = __riscv_vmsne_vv_i32m2_b16(dstv, vy, vl);
        vbool16_t mmove = __riscv_vmand_mm_b16(mnz, mdst_ne, vl);
        __riscv_vse32_v_i32m2_m(mmove, rowp, vzero, vl);

        dstv = __riscv_vsub_vx_i32m2_m(mnz, dstv, 1, vl);
    }
}
