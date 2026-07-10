/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6046
 * Dataset record id: teacher::codenet_3def65f2033ae45b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3def65f2033ae45b_simple_seed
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
char *reverse_string(const char *restrict str, char *restrict res, unsigned int n) {
    for (unsigned int i = 0; i < n; ++i) {
        res[i] = str[n - 1u - i];
    }
    res[n] = '\0';
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *reverse_string(const char *restrict str, char *restrict res, unsigned int n)
{
    size_t i = 0;
    while (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)n - i);
        const uint8_t *base = (const uint8_t *)str + ((size_t)n - 1u - i);
        vuint8m1_t v = __riscv_vlse8_v_u8m1(base, (ptrdiff_t)-1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)res + i, v, vl);
        i += vl;
    }
    res[n] = '\0';
    return res;
}
