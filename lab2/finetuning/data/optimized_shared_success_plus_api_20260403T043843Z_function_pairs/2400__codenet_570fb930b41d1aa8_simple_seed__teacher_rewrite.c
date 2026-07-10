/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2400
 * Dataset record id: teacher::codenet_570fb930b41d1aa8_simple_seed::grounded_direct_v1
 * sample_id: codenet_570fb930b41d1aa8_simple_seed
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
_Bool ok(const _Bool field[restrict 21][21]) {
    _Bool all_true = 1;
    for (int i = 0; i < 21; ++i) {
        for (int j = 0; j < 21; ++j) {
            all_true &= field[i][j];
        }
    }
    return all_true;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool ok(const _Bool field[restrict 21][21])
{
    const unsigned char *p = (const unsigned char *)field;
    const size_t n = (size_t)(21u * 21u);

    size_t vlmax = __riscv_vsetvlmax_e8m1();
    vuint8m1_t vacc = __riscv_vmv_v_x_u8m1((uint8_t)1, vlmax);

    size_t idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e8m1(n - idx);
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(p + idx), vl);
        vacc = __riscv_vand_vv_u8m1_tu(vacc, vacc, v, vl);
        idx += vl;
    }

    vuint8m1_t vred_init = __riscv_vmv_v_x_u8m1((uint8_t)1, vlmax);
    vuint8m1_t vred = __riscv_vredminu_vs_u8m1_u8m1(vacc, vred_init, vlmax);
    uint8_t out;
    __riscv_vse8_v_u8m1(&out, vred, 1);
    return (_Bool)(out != 0);
}
