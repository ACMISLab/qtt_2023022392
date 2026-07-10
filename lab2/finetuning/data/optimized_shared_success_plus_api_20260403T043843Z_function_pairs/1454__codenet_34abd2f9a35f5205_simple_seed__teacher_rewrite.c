/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1454
 * Dataset record id: teacher::codenet_34abd2f9a35f5205_simple_seed::grounded_direct_v1
 * sample_id: codenet_34abd2f9a35f5205_simple_seed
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
int clear_vertical_groups(int a[restrict 5][10]) {
    int ret = 0;
    for (int j = 0; j < 10; ++j) {
        for (int i = 0; i < 3; ++i) {
            int v = a[i][j];
            int hit = (v != 0) && (v == a[i + 1][j]) && (v == a[i + 2][j]);
            int zero3 = hit && (i + 3 < 5) && (v == a[i + 3][j]);
            int zero4 = zero3 && (i + 4 < 5) && (v == a[i + 4][j]);

            if (zero4) a[i + 4][j] = 0;
            if (zero3) a[i + 3][j] = 0;
            if (hit) {
                a[i][j] = 0;
                a[i + 1][j] = 0;
                a[i + 2][j] = 0;
                ret = 1;
            }
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_vertical_groups(int a[restrict 5][10]) {
    size_t vl = __riscv_vsetvl_e32m8((size_t)10);

    vint32m8_t r0 = __riscv_vle32_v_i32m8((const int32_t *)&a[0][0], vl);
    vint32m8_t r1 = __riscv_vle32_v_i32m8((const int32_t *)&a[1][0], vl);
    vint32m8_t r2 = __riscv_vle32_v_i32m8((const int32_t *)&a[2][0], vl);
    vint32m8_t r3 = __riscv_vle32_v_i32m8((const int32_t *)&a[3][0], vl);
    vint32m8_t r4 = __riscv_vle32_v_i32m8((const int32_t *)&a[4][0], vl);

    vbool4_t nz0 = __riscv_vmsne_vx_i32m8_b4(r0, 0, vl);
    vbool4_t eq01 = __riscv_vmseq_vv_i32m8_b4(r0, r1, vl);
    vbool4_t eq02 = __riscv_vmseq_vv_i32m8_b4(r0, r2, vl);
    vbool4_t hit0 = __riscv_vmand_mm_b4(nz0, __riscv_vmand_mm_b4(eq01, eq02, vl), vl);
    vbool4_t eq03 = __riscv_vmseq_vv_i32m8_b4(r0, r3, vl);
    vbool4_t zero3_0 = __riscv_vmand_mm_b4(hit0, eq03, vl);
    vbool4_t eq04 = __riscv_vmseq_vv_i32m8_b4(r0, r4, vl);
    vbool4_t zero4_0 = __riscv_vmand_mm_b4(zero3_0, eq04, vl);

    r4 = __riscv_vmerge_vxm_i32m8(r4, 0, zero4_0, vl);
    r3 = __riscv_vmerge_vxm_i32m8(r3, 0, zero3_0, vl);
    r0 = __riscv_vmerge_vxm_i32m8(r0, 0, hit0, vl);
    r1 = __riscv_vmerge_vxm_i32m8(r1, 0, hit0, vl);
    r2 = __riscv_vmerge_vxm_i32m8(r2, 0, hit0, vl);

    vbool4_t nz1 = __riscv_vmsne_vx_i32m8_b4(r1, 0, vl);
    vbool4_t eq12 = __riscv_vmseq_vv_i32m8_b4(r1, r2, vl);
    vbool4_t eq13 = __riscv_vmseq_vv_i32m8_b4(r1, r3, vl);
    vbool4_t hit1 = __riscv_vmand_mm_b4(nz1, __riscv_vmand_mm_b4(eq12, eq13, vl), vl);
    vbool4_t eq14 = __riscv_vmseq_vv_i32m8_b4(r1, r4, vl);
    vbool4_t zero3_1 = __riscv_vmand_mm_b4(hit1, eq14, vl);

    r4 = __riscv_vmerge_vxm_i32m8(r4, 0, zero3_1, vl);
    r1 = __riscv_vmerge_vxm_i32m8(r1, 0, hit1, vl);
    r2 = __riscv_vmerge_vxm_i32m8(r2, 0, hit1, vl);
    r3 = __riscv_vmerge_vxm_i32m8(r3, 0, hit1, vl);

    vbool4_t nz2 = __riscv_vmsne_vx_i32m8_b4(r2, 0, vl);
    vbool4_t eq23 = __riscv_vmseq_vv_i32m8_b4(r2, r3, vl);
    vbool4_t eq24 = __riscv_vmseq_vv_i32m8_b4(r2, r4, vl);
    vbool4_t hit2 = __riscv_vmand_mm_b4(nz2, __riscv_vmand_mm_b4(eq23, eq24, vl), vl);

    r2 = __riscv_vmerge_vxm_i32m8(r2, 0, hit2, vl);
    r3 = __riscv_vmerge_vxm_i32m8(r3, 0, hit2, vl);
    r4 = __riscv_vmerge_vxm_i32m8(r4, 0, hit2, vl);

    __riscv_vse32_v_i32m8((int32_t *)&a[0][0], r0, vl);
    __riscv_vse32_v_i32m8((int32_t *)&a[1][0], r1, vl);
    __riscv_vse32_v_i32m8((int32_t *)&a[2][0], r2, vl);
    __riscv_vse32_v_i32m8((int32_t *)&a[3][0], r3, vl);
    __riscv_vse32_v_i32m8((int32_t *)&a[4][0], r4, vl);

    vbool4_t hit_any = __riscv_vmor_mm_b4(hit0, hit1, vl);
    hit_any = __riscv_vmor_mm_b4(hit_any, hit2, vl);
    return (__riscv_vcpop_m_b4(hit_any, vl) != 0);
}
