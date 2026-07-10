/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1376
 * Dataset record id: teacher::codenet_31670d85874a70f2_simple_seed::grounded_direct_v1
 * sample_id: codenet_31670d85874a70f2_simple_seed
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
void split(const char *restrict s, int i, char *restrict temp) {
    int n = 0;
    while (s[n] != '\0') {
        ++n;
    }

    if (i < -1) {
        i = -1;
    }
    if (i >= n) {
        i = n - 1;
    }

    int k = 0;
    for (int j = 0; j <= i; ++j) {
        temp[k++] = s[j];
    }
    for (int j = n - 1; j > i; --j) {
        temp[k++] = s[j];
    }
    temp[k] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split(const char *restrict s, int i, char *restrict temp)
{
    int n = 0;
    while (s[n] != '\0') {
        ++n;
    }

    if (i < -1) {
        i = -1;
    }
    if (i >= n) {
        i = n - 1;
    }

    int prefix_len = i + 1;
    int copied = 0;
    while (copied < prefix_len) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(prefix_len - copied));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(s + copied), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(temp + copied), v, vl);
        copied += (int)vl;
    }

    int suffix_len = n - prefix_len;
    const uint8_t *sp = (const uint8_t *)s + (ptrdiff_t)(n - 1);
    uint8_t *dp = (uint8_t *)temp + (ptrdiff_t)prefix_len;
    while (suffix_len > 0) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)suffix_len);
        vuint8m8_t v = __riscv_vlse8_v_u8m8(sp, (ptrdiff_t)-1, vl);
        __riscv_vse8_v_u8m8(dp, v, vl);
        sp -= (ptrdiff_t)vl;
        dp += (ptrdiff_t)vl;
        suffix_len -= (int)vl;
    }

    temp[n] = '\0';
}
