/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2458
 * Dataset record id: teacher::codenet_593541d00bf2adb2_simple_seed::grounded_direct_v1
 * sample_id: codenet_593541d00bf2adb2_simple_seed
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
void codenet_simple_seed_v2(int n, const int p[restrict static 6][n], int *restrict out) {
    for (int i = 0; i < n; ++i) {
        int l = 2;
        int r = 3;
        int active = (p[2][i] != 0);

        while (active && l > 0 && p[l][i] == p[l - 1][i]) {
            --l;
        }

        while (active && r < 5 && p[r][i] == p[r + 1][i]) {
            ++r;
        }

        out[i] = active ? (r - l + 1) : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_v2(int n, const int p[restrict static 6][n], int *restrict out)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)&p[0][i], vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)&p[1][i], vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)&p[2][i], vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1((const int32_t *)&p[3][i], vl);
        vint32m1_t v4 = __riscv_vle32_v_i32m1((const int32_t *)&p[4][i], vl);
        vint32m1_t v5 = __riscv_vle32_v_i32m1((const int32_t *)&p[5][i], vl);

        vbool32_t active = __riscv_vmsne_vx_i32m1_b32(v2, 0, vl);

        vbool32_t eq21 = __riscv_vmseq_vv_i32m1_b32(v2, v1, vl);
        vbool32_t eq10 = __riscv_vmseq_vv_i32m1_b32(v1, v0, vl);
        vbool32_t eq34 = __riscv_vmseq_vv_i32m1_b32(v3, v4, vl);
        vbool32_t eq45 = __riscv_vmseq_vv_i32m1_b32(v4, v5, vl);

        vbool32_t eq210 = __riscv_vmand_mm_b32(eq21, eq10, vl);
        vbool32_t eq345 = __riscv_vmand_mm_b32(eq34, eq45, vl);

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t a1 = __riscv_vmerge_vxm_i32m1(z, 1, eq21, vl);
        vint32m1_t a2 = __riscv_vmerge_vxm_i32m1(z, 1, eq210, vl);
        vint32m1_t b1 = __riscv_vmerge_vxm_i32m1(z, 1, eq34, vl);
        vint32m1_t b2 = __riscv_vmerge_vxm_i32m1(z, 1, eq345, vl);

        vint32m1_t l = __riscv_vmv_v_x_i32m1(2, vl);
        l = __riscv_vsub_vv_i32m1(l, a1, vl);
        l = __riscv_vsub_vv_i32m1(l, a2, vl);

        vint32m1_t r = __riscv_vmv_v_x_i32m1(3, vl);
        r = __riscv_vadd_vv_i32m1(r, b1, vl);
        r = __riscv_vadd_vv_i32m1(r, b2, vl);

        vint32m1_t len = __riscv_vsub_vv_i32m1(r, l, vl);
        len = __riscv_vadd_vx_i32m1(len, 1, vl);

        vbool32_t inactive = __riscv_vmnot_m_b32(active, vl);
        vint32m1_t outv = __riscv_vmerge_vxm_i32m1(len, 0, inactive, vl);

        __riscv_vse32_v_i32m1((int32_t *)&out[i], outv, vl);
        i += (int)vl;
    }
}
