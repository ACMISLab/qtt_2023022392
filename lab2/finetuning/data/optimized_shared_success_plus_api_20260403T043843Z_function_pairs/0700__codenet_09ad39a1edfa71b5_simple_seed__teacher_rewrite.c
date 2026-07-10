/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0700
 * Dataset record id: teacher::codenet_09ad39a1edfa71b5_simple_seed::grounded_direct_v1
 * sample_id: codenet_09ad39a1edfa71b5_simple_seed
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
void fill_digit_array(const char *restrict a, int l, int *restrict array) {
    int len = 0;
    for (; a[len] != '\0'; ++len) {
    }
    for (int i = 0; i < l; ++i) {
        array[i] = (i < len) ? (a[i] - '0') : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_digit_array(const char *restrict a, int l, int *restrict array)
{
    int len = 0;
    for (; a[len] != '\0'; ++len) {
    }

    if (l <= 0) {
        return;
    }

    int i = 0;
    while (i < l) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)array + i, v0, vl);
        i += (int)vl;
    }

    int m = (len < l) ? len : l;
    i = 0;
    while (i < m) {
        size_t vl = __riscv_vsetvl_e8mf4((size_t)(m - i));

        const uint8_t *p = (const uint8_t *)(const void *)(a + i);
        vuint8mf4_t v8 = __riscv_vle8_v_u8mf4(p, vl);
        vuint32m1_t v32 = __riscv_vzext_vf4_u32m1(v8, vl);
        v32 = __riscv_vsub_vx_u32m1(v32, (unsigned int)'0', vl);
        __riscv_vse32_v_u32m1((uint32_t *)(void *)(array + i), v32, vl);

        i += (int)vl;
    }
}
