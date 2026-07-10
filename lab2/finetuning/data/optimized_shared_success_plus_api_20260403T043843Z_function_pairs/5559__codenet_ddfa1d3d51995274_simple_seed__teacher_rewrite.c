/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5559
 * Dataset record id: teacher::codenet_ddfa1d3d51995274_simple_seed::grounded_direct_v1
 * sample_id: codenet_ddfa1d3d51995274_simple_seed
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
_Bool same_all(const char *restrict str, int n) {
    char c = (n > 0) ? str[0] : 0;
    int mismatch = 0;
    for (int i = 1; i < n; ++i) {
        mismatch |= (str[i] != c);
    }
    return mismatch == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool same_all(const char *restrict str, int n)
{
    if (n <= 1) {
        return 1;
    }

    const uint8_t c = (uint8_t)str[0];
    const uint8_t *p = (const uint8_t *)str + 1;
    size_t remaining = (size_t)(n - 1);

    size_t vlmax = __riscv_vsetvl_e8m8(remaining);
    vuint8m8_t acc = __riscv_vmv_v_x_u8m8(0, vlmax);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e8m8(remaining);
        vuint8m8_t v = __riscv_vle8_v_u8m8(p, vl);
        vuint8m8_t diff = __riscv_vxor_vx_u8m8(v, c, vl);
        acc = __riscv_vor_vv_u8m8(acc, diff, vl);

        p += vl;
        remaining -= vl;
    }

    vuint8m1_t red = __riscv_vredor_vs_u8m8_u8m1(
        acc, __riscv_vmv_v_x_u8m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_u8m1_u8(red) == 0;
}
