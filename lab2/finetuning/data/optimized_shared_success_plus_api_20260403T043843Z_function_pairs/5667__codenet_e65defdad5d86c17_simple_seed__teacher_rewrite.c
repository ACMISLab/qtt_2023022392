/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5667
 * Dataset record id: teacher::codenet_e65defdad5d86c17_simple_seed::grounded_direct_v1
 * sample_id: codenet_e65defdad5d86c17_simple_seed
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
int update_max_from_osen(const int *osen, int R, int C, int max) {
    int val = 0;
    for (int i = 0; i < C; i++) {
        int count = 0;
        for (int j = 0; j < R; j++) {
            if (osen[j * C + i] == 0) {
                count++;
            }
        }
        if (count <= R / 2) {
            val += (R - count);
        } else {
            val += count;
        }
    }
    if (val > max) {
        max = val;
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_max_from_osen(const int *osen, int R, int C, int max)
{
    int32_t val = 0;
    if (!osen || R <= 0 || C <= 0) {
        if (val > max) {
            max = (int)val;
        }
        return max;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)C);
    vint32m1_t vval_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < C; i += (int)__riscv_vsetvl_e32m1((size_t)(C - i))) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));

        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (int j = 0; j < R; j++) {
            const int32_t *row = (const int32_t *)(osen + (size_t)j * (size_t)C + i);
            vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vl);
        }

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        vint32m1_t vR_minus = __riscv_vsub_vv_i32m1(vR, vcount, vl);
        vint32m1_t vcontrib = __riscv_vmax_vv_i32m1(vcount, vR_minus, vl);
        vval_acc = __riscv_vadd_vv_i32m1(vval_acc, vcontrib, vl);
    }

    vint32m1_t vtot = vval_acc;
    vint32m1_t vzero_sum = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (size_t shift = 1; shift < vlmax; shift <<= 1) {
        vint32m1_t vshifted = __riscv_vslideup_vx_i32m1(vzero_sum, vtot, shift, vlmax);
        vtot = __riscv_vadd_vv_i32m1(vtot, vshifted, vlmax);
    }
    val = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vtot, vlmax - 1, vlmax));

    if (val > max) {
        max = (int)val;
    }
    return max;
}
