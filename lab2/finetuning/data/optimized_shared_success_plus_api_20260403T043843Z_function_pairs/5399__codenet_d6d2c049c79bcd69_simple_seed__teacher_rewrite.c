/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5399
 * Dataset record id: teacher::codenet_d6d2c049c79bcd69_simple_seed::grounded_direct_v1
 * sample_id: codenet_d6d2c049c79bcd69_simple_seed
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
void init_years_days(int *restrict years, int days[restrict static 2][11]) {
    for (int i = 1; i <= 10; ++i) {
        years[i] = 195;
        days[1][i] = 20;
        days[0][i] = (i % 2 == 0) ? 19 : 20;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_years_days(int *restrict years, int days[restrict static 2][11])
{
    const size_t vl = __riscv_vsetvl_e32m8(10);

    vint32m8_t vy = __riscv_vmv_v_x_i32m8(195, vl);
    __riscv_vse32_v_i32m8((int32_t *)(years + 1), vy, vl);

    vint32m8_t v20 = __riscv_vmv_v_x_i32m8(20, vl);
    __riscv_vse32_v_i32m8((int32_t *)&days[1][1], v20, vl);

    vuint32m8_t vid = __riscv_vid_v_u32m8(vl);
    vuint32m8_t vpos = __riscv_vadd_vx_u32m8(vid, 1u, vl);
    vuint32m8_t vpar = __riscv_vand_vx_u32m8(vpos, 1u, vl);
    vbool4_t meven = __riscv_vmseq_vx_u32m8_b4(vpar, 0u, vl);

    vint32m8_t v19 = __riscv_vmv_v_x_i32m8(19, vl);
    vint32m8_t vd0 = __riscv_vmerge_vvm_i32m8(v20, v19, meven, vl);
    __riscv_vse32_v_i32m8((int32_t *)&days[0][1], vd0, vl);
}
