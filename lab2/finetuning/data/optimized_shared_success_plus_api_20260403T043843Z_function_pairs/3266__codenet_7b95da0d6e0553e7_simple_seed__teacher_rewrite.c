/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3266
 * Dataset record id: teacher::codenet_7b95da0d6e0553e7_simple_seed::grounded_direct_v1
 * sample_id: codenet_7b95da0d6e0553e7_simple_seed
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
_Bool isClear(const _Bool jewels[restrict static 21][21]) {
    const _Bool *restrict p = &jewels[0][0];
    unsigned int clear = 1u;
    for (int i = 0; i < 441; ++i) {
        clear &= (unsigned int)(p[i] == 0);
    }
    return (_Bool)clear;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool isClear(const _Bool jewels[restrict static 21][21])
{
    const unsigned char *p = (const unsigned char *)&jewels[0][0];
    const size_t n = 441;

    size_t vlmax = __riscv_vsetvlmax_e8m1();
    vuint8m1_t vor_acc = __riscv_vmv_v_x_u8m1(0, vlmax);

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1(n - i);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vl);
        vor_acc = __riscv_vor_vv_u8m1_tu(vor_acc, vor_acc, v, vl);
        i += vl;
    }

    vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vlmax);
    vuint8m1_t vred = __riscv_vredor_vs_u8m1_u8m1(vor_acc, vzero, vlmax);
    unsigned char any = __riscv_vmv_x_s_u8m1_u8(vred);
    return (_Bool)(any == 0);
}
