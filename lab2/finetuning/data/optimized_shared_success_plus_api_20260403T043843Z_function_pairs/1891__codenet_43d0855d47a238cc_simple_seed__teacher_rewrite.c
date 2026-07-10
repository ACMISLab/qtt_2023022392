/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1891
 * Dataset record id: teacher::codenet_43d0855d47a238cc_simple_seed::grounded_direct_v1
 * sample_id: codenet_43d0855d47a238cc_simple_seed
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
void find_center_run_bounds(int n,
                            const int data[restrict static 5][n],
                            int *restrict lt_out,
                            int *restrict rt_out) {
    for (int i = 0; i < n; ++i) {
        const int center = data[2][i];
        int lt = 2;
        int rt = 2;

        while (lt >= 0 && data[lt][i] == center) {
            --lt;
        }
        lt += (lt >= 0);

        while (rt <= 4 && data[rt][i] == center) {
            ++rt;
        }
        rt -= (rt <= 4);

        lt_out[i] = lt;
        rt_out[i] = rt;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void find_center_run_bounds(int n, const int data[restrict static 5][n], int *restrict lt_out, int *restrict rt_out)
{
    if (n <= 0) {
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)&data[2][i], vl);

        const vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)&data[0][i], vl);
        const vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)&data[1][i], vl);
        const vint32m1_t v3 = __riscv_vle32_v_i32m1((const int32_t *)&data[3][i], vl);
        const vint32m1_t v4 = __riscv_vle32_v_i32m1((const int32_t *)&data[4][i], vl);

        const vbool32_t m1 = __riscv_vmseq_vv_i32m1_b32(v1, vcenter, vl);
        const vbool32_t m0 = __riscv_vmseq_vv_i32m1_b32(v0, vcenter, vl);
        const vbool32_t m10 = __riscv_vmand_mm_b32(m1, m0, vl);

        const vbool32_t m3 = __riscv_vmseq_vv_i32m1_b32(v3, vcenter, vl);
        const vbool32_t m4 = __riscv_vmseq_vv_i32m1_b32(v4, vcenter, vl);
        const vbool32_t m34 = __riscv_vmand_mm_b32(m3, m4, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vtwo = __riscv_vmv_v_x_i32m1(2, vl);

        const vint32m1_t ve1 = __riscv_vmerge_vxm_i32m1(vzero, 1, m1, vl);
        const vint32m1_t ve10 = __riscv_vmerge_vxm_i32m1(vzero, 1, m10, vl);
        const vint32m1_t ve3 = __riscv_vmerge_vxm_i32m1(vzero, 1, m3, vl);
        const vint32m1_t ve34 = __riscv_vmerge_vxm_i32m1(vzero, 1, m34, vl);

        vint32m1_t vlt = __riscv_vsub_vv_i32m1(vtwo, ve1, vl);
        vint32m1_t vtmp = __riscv_vadd_vv_i32m1(ve10, ve10, vl);
        vlt = __riscv_vsub_vv_i32m1(vlt, vtmp, vl);

        vint32m1_t vrt = __riscv_vadd_vv_i32m1(vtwo, ve3, vl);
        vtmp = __riscv_vadd_vv_i32m1(ve34, ve34, vl);
        vrt = __riscv_vadd_vv_i32m1(vrt, vtmp, vl);

        __riscv_vse32_v_i32m1((int32_t *)&lt_out[i], vlt, vl);
        __riscv_vse32_v_i32m1((int32_t *)&rt_out[i], vrt, vl);

        i += (int)vl;
    }
}
