/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5664
 * Dataset record id: teacher::codenet_e65b9196dd964ccb_simple_seed::grounded_direct_v1
 * sample_id: codenet_e65b9196dd964ccb_simple_seed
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
_Bool ok(const _Bool field[restrict static 21][21]) {
    const _Bool *restrict p = &field[0][0];
    _Bool all_true = 1;
    for (int i = 0; i < 21 * 21; ++i) {
        all_true = (_Bool)(all_true & p[i]);
    }
    return all_true;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool ok(const _Bool field[restrict static 21][21]) {
    const uint8_t *restrict p = (const uint8_t *)(const void *)&field[0][0];
    const size_t n = 21u * 21u;

    size_t vlmax = __riscv_vsetvlmax_e8m8();
    vuint8m8_t vacc = __riscv_vmv_v_x_u8m8(1, vlmax);

    for (size_t i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m8(n - i);
        vuint8m8_t v = __riscv_vle8_v_u8m8(p + i, vl);
        v = __riscv_vminu_vx_u8m8(v, 1, vl);
        vacc = __riscv_vand_vv_u8m8(vacc, v, vl);
        i += vl;
    }

    vuint8m1_t vinit = __riscv_vmv_v_x_u8m1(1, 1);
    vuint8m1_t vred = __riscv_vredand_vs_u8m8_u8m1(vacc, vinit, vlmax);
    return (_Bool)__riscv_vmv_x_s_u8m1_u8(vred);
}
