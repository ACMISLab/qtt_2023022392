/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5926
 * Dataset record id: teacher::codenet_fd03018cb1869394_simple_seed::grounded_direct_v1
 * sample_id: codenet_fd03018cb1869394_simple_seed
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
_Bool isClear(const _Bool jewels[restrict 21][21]) {
    const _Bool *restrict p = &jewels[0][0];
    unsigned int all_zero = 1u;
    for (int i = 0; i < 441; ++i) {
        all_zero &= (unsigned int)(p[i] == 0);
    }
    return (_Bool)(all_zero != 0u);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool isClear(const _Bool jewels[restrict 21][21])
{
    const uint8_t *p = (const uint8_t *)(const void *)&jewels[0][0];
    size_t n = 441u;

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    vuint8m1_t acc = __riscv_vmv_v_x_u8m1(0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= n; i += vlmax) {
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + i, vlmax);
        acc = __riscv_vor_vv_u8m1(acc, v, vlmax);
    }

    vuint8m1_t red = __riscv_vredor_vs_u8m1_u8m1(acc, __riscv_vmv_v_x_u8m1(0, vlmax), vlmax);
    uint8_t buf[vlmax];
    __riscv_vse8_v_u8m1(buf, red, vlmax);
    uint8_t any = buf[0];

    for (; i < n; ++i) {
        any |= p[i];
    }

    return (_Bool)(any == 0);
}
