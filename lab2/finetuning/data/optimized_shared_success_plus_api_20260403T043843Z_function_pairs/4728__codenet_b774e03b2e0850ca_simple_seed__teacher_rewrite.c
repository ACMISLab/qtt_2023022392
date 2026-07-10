/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4728
 * Dataset record id: teacher::codenet_b774e03b2e0850ca_simple_seed::grounded_direct_v1
 * sample_id: codenet_b774e03b2e0850ca_simple_seed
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
void reverse_string(const char *restrict st, char *restrict re_line, int size) {
    int n = size > 0 ? size : 0;
    for (int i = 0; i < n; ++i) {
        re_line[i] = st[n - 1 - i];
    }
    re_line[n] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_string(const char *restrict st, char *restrict re_line, int size)
{
    size_t n = (size > 0) ? (size_t)size : 0;
    size_t i = 0;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1(n - i);

        const uint8_t *src = (const uint8_t *)st + (n - 1 - i);
        vuint8m1_t v = __riscv_vlse8_v_u8m1(src, (ptrdiff_t)-1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)re_line + i, v, vl);
        i += vl;
    }

    re_line[n] = '\0';
}
