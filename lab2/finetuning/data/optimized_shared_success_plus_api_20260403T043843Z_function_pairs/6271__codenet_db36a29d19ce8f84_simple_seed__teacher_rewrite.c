/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6271
 * Dataset record id: teacher::codenet_db36a29d19ce8f84_simple_seed::whitelist_strict_v1
 * sample_id: codenet_db36a29d19ce8f84_simple_seed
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
void compact_nonzero_to_bottom_5(int h, int (*restrict s)[5]) {
    for (int j = 0; j < 5; ++j) {
        int d = h - 1;
        for (int i = h - 1; i >= 0; --i) {
            if (s[i][j] != 0) {
                int tmp = s[i][j];
                s[i][j] = s[d][j];
                s[d][j] = tmp;
                --d;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_nonzero_to_bottom_5(int h, int (*restrict s)[5]) {
    if (h <= 0) {
        return;
    }

    const size_t vl = __riscv_vsetvl_e32m1(5);
    const vuint32m1_t vj = __riscv_vid_v_u32m1(vl);
    vint32m1_t vd = __riscv_vmv_v_x_i32m1(h - 1, vl);

    for (int i = h - 1; i >= 0; --i) {
        vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&s[i][0], vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vl);

        vuint32m1_t idx =
            __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vd), 5u, vl);
        idx = __riscv_vadd_vv_u32m1(idx, vj, vl);
        idx = __riscv_vsll_vx_u32m1(idx, 2, vl);

        vint32m1_t vdst = __riscv_vluxei32_v_i32m1((const int32_t *)s, idx, vl);
        __riscv_vsuxei32_v_i32m1_m(m, (int32_t *)s, idx, vrow, vl);

        vrow = __riscv_vmerge_vvm_i32m1(vrow, vdst, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)&s[i][0], vrow, vl);

        vint32m1_t vd_dec = __riscv_vsub_vx_i32m1(vd, 1, vl);
        vd = __riscv_vmerge_vvm_i32m1(vd, vd_dec, m, vl);
    }
}
