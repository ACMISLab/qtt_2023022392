/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3031
 * Dataset record id: teacher::codenet_70823fcd1d98de30_simple_seed::grounded_direct_v1
 * sample_id: codenet_70823fcd1d98de30_simple_seed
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
void reverse_string(const char *restrict a, char *restrict r, int n) {
    for (int i = 0; i < n; ++i) {
        r[i] = a[n - 1 - i];
    }
    r[n] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_string(const char *restrict a, char *restrict r, int n)
{
    if (n <= 0) {
        r[n] = '\0';
        return;
    }

    const int8_t *src = (const int8_t *)(const void *)(a + (n - 1));
    int8_t *dst = (int8_t *)(void *)r;
    int remaining = n;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);

        vint8m8_t v = __riscv_vlse8_v_i8m8(src, (ptrdiff_t)-1, vl);
        __riscv_vse8_v_i8m8(dst, v, vl);

        remaining -= (int)vl;
        dst += (ptrdiff_t)vl;
        if (remaining == 0) {
            break;
        }
        src -= (ptrdiff_t)vl;
    }

    r[n] = '\0';
}
