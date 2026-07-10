/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4350
 * Dataset record id: teacher::codenet_a7028d25f3bdaf50_simple_seed::grounded_direct_v1
 * sample_id: codenet_a7028d25f3bdaf50_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
int rmn_parseInt(const unsigned char *restrict s, int len) {
    int has_nonzero = 0;
    for (int i = 0; i < len; ++i) {
        has_nonzero |= (s[i] != 0);
    }
    return has_nonzero;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rmn_parseInt(const unsigned char *restrict s, int len)
{
    if (len <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    vuint8m1_t vacc = __riscv_vmv_v_x_u8m1(0, vlmax);

    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(s + i), vl);
        vacc = __riscv_vor_vv_u8m1(vacc, v, vl);
        i += (int)vl;
    }

    vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vlmax);
    vuint8m1_t vred = __riscv_vredor_vs_u8m1_u8m1(vacc, vzero, vlmax);
    uint8_t r = __riscv_vmv_x_s_u8m1_u8(vred);
    return r != 0;
}
