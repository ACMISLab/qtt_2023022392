/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2690
 * Dataset record id: teacher::codenet_62ef9c95f629351b_simple_seed::grounded_direct_v1
 * sample_id: codenet_62ef9c95f629351b_simple_seed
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
void fill_row_from_above(int i, int (*restrict vv)[5]) {
    int j = 0;
    while (j < 5) {
        if (vv[i][j] == 0) {
            int p = i - 1;
            while (p >= 0 && vv[p][j] == 0) {
                --p;
            }
            if (p >= 0) {
                vv[i][j] = vv[p][j];
                vv[p][j] = 0;
            }
        }
        ++j;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_row_from_above(int i, int (*restrict vv)[5])
{
    size_t vl = __riscv_vsetvl_e32m2(5);
    int32_t *row_i = (int32_t *)&vv[i][0];

    vint32m2_t vcur = __riscv_vle32_v_i32m2((const int32_t *)row_i, vl);
    vbool16_t need = __riscv_vmseq_vx_i32m2_b16(vcur, 0, vl);
    if (__riscv_vcpop_m_b16(need, vl) == 0) {
        return;
    }

    vint32m2_t vzero = __riscv_vmv_v_x_i32m2(0, vl);

    for (int p = i - 1; p >= 0; --p) {
        int32_t *row_p = (int32_t *)&vv[p][0];
        vint32m2_t vrow = __riscv_vle32_v_i32m2((const int32_t *)row_p, vl);

        vbool16_t nonzero = __riscv_vmsne_vx_i32m2_b16(vrow, 0, vl);
        vbool16_t take = __riscv_vmand_mm_b16(need, nonzero, vl);
        if (__riscv_vcpop_m_b16(take, vl) == 0) {
            continue;
        }

        vcur = __riscv_vmerge_vvm_i32m2(vcur, vrow, take, vl);
        vrow = __riscv_vmerge_vvm_i32m2(vrow, vzero, take, vl);
        __riscv_vse32_v_i32m2((int32_t *)row_p, vrow, vl);

        need = __riscv_vmand_mm_b16(need, __riscv_vmnot_m_b16(take, vl), vl);
        if (__riscv_vcpop_m_b16(need, vl) == 0) {
            break;
        }
    }

    __riscv_vse32_v_i32m2((int32_t *)row_i, vcur, vl);
}
