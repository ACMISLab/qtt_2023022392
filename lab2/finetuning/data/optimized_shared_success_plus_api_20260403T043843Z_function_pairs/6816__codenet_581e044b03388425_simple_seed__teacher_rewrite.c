/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6816
 * Dataset record id: teacher::codenet_581e044b03388425_simple_seed::grounded_direct_v1
 * sample_id: codenet_581e044b03388425_simple_seed
 * split: val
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
char *rev_str(const char *restrict s, int start, int end, char *restrict t) {
    int n = end - start;
    if (n < 0) n = 0;
    for (int i = 0; i < n; ++i) {
        t[i] = s[end - 1 - i];
    }
    t[n] = '\0';
    return t;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *rev_str(const char *restrict s, int start, int end, char *restrict t)
{
    int n = end - start;
    if (n < 0) n = 0;

    const unsigned char *src = (const unsigned char *)s;
    unsigned char *dst = (unsigned char *)t;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        const unsigned char *base = src + (end - 1 - i);
        vuint8m8_t v = __riscv_vlse8_v_u8m8(base, -1, vl);
        __riscv_vse8_v_u8m8(dst + i, v, vl);
        i += (int)vl;
    }

    t[n] = '\0';
    return t;
}
