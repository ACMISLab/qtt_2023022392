/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6121
 * Dataset record id: teacher::codenet_74673061056e8d1b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_74673061056e8d1b_simple_seed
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
int simple_seed(int n, int puzzle[restrict static 5][n], const unsigned char *restrict take_else_mask) {
    int ret = 0;
    for (int j = 0; j < n; ++j) {
        int take_else = take_else_mask[j] != 0;
        int v1 = puzzle[1][j];
        int v2 = puzzle[2][j];
        int v3 = puzzle[3][j];
        int v4 = puzzle[4][j];

        ret += take_else ? 4 * v1 : 0;
        puzzle[1][j] = take_else ? -1 : v1;
        puzzle[2][j] = take_else ? -1 : v2;
        puzzle[3][j] = take_else ? -1 : v3;
        puzzle[4][j] = take_else ? -1 : v4;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, int puzzle[restrict static 5][n], const unsigned char *restrict take_else_mask)
{
    if (n <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)n);
    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vlmax);
    vint32m4_t vacc = vzero;

    int j = 0;
    while (j < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j));

        vuint8m1_t mb = __riscv_vle8_v_u8m1(take_else_mask + j, vl);
        vbool8_t take = __riscv_vmsne_vx_u8m1_b8(mb, 0, vl);

        vint32m4_t v1 = __riscv_vle32_v_i32m4((const int32_t *)&puzzle[1][j], vl);
        vint32m4_t v4 = __riscv_vmul_vx_i32m4(v1, 4, vl);
        vint32m4_t vcontrib = __riscv_vmerge_vvm_i32m4(vzero, v4, take, vl);
        vacc = __riscv_vadd_vv_i32m4(vacc, vcontrib, vl);

        vint32m4_t n1 = __riscv_vmerge_vxm_i32m4(v1, -1, take, vl);
        __riscv_vse32_v_i32m4((int32_t *)&puzzle[1][j], n1, vl);

        vint32m4_t v2 = __riscv_vle32_v_i32m4((const int32_t *)&puzzle[2][j], vl);
        vint32m4_t n2 = __riscv_vmerge_vxm_i32m4(v2, -1, take, vl);
        __riscv_vse32_v_i32m4((int32_t *)&puzzle[2][j], n2, vl);

        vint32m4_t v3 = __riscv_vle32_v_i32m4((const int32_t *)&puzzle[3][j], vl);
        vint32m4_t n3 = __riscv_vmerge_vxm_i32m4(v3, -1, take, vl);
        __riscv_vse32_v_i32m4((int32_t *)&puzzle[3][j], n3, vl);

        vint32m4_t v4p = __riscv_vle32_v_i32m4((const int32_t *)&puzzle[4][j], vl);
        vint32m4_t n4 = __riscv_vmerge_vxm_i32m4(v4p, -1, take, vl);
        __riscv_vse32_v_i32m4((int32_t *)&puzzle[4][j], n4, vl);

        j += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vres = __riscv_vredsum_vs_i32m4_i32m1(vacc, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vres);
}
