/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7203
 * Dataset record id: teacher::codenet_fa2a41083c29a1c9_simple_seed::whitelist_strict_v1
 * sample_id: codenet_fa2a41083c29a1c9_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int build_split_reverse(const char *str, int n, int split, char *out) {
    if (split < 0) split = 0;
    if (split > n) split = n;
    for (int j = 0; j < n; ++j) {
        int src = (j < split) ? (split - 1 - j) : (n - 1 - (j - split));
        out[j] = str[src];
    }
    out[n] = '\0';
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_split_reverse(const char *str, int n, int split, char *out)
{
    if (split < 0)
        split = 0;
    if (split > n)
        split = n;

    const uint8_t *src = (const uint8_t *)str;
    uint8_t *dst = (uint8_t *)out;

    for (int j = 0; j < split;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(split - j));
        const uint8_t *base = src + (size_t)(split - 1 - j);
        vuint8m8_t v = __riscv_vlse8_v_u8m8(base, -1, vl);
        __riscv_vse8_v_u8m8(dst + j, v, vl);
        j += (int)vl;
    }

    for (int j = 0; j < (n - split);) {
        int rem = (n - split) - j;
        size_t vl = __riscv_vsetvl_e8m8((size_t)rem);
        const uint8_t *base = src + (size_t)(n - 1 - j);
        vuint8m8_t v = __riscv_vlse8_v_u8m8(base, -1, vl);
        __riscv_vse8_v_u8m8(dst + split + j, v, vl);
        j += (int)vl;
    }

    out[n] = '\0';
    return n;
}
