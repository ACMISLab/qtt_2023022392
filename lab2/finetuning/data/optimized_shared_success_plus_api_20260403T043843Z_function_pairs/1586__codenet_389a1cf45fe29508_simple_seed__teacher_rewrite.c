/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1586
 * Dataset record id: teacher::codenet_389a1cf45fe29508_simple_seed::grounded_direct_v1
 * sample_id: codenet_389a1cf45fe29508_simple_seed
 * split: train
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
void build_split_forms(const char *s, int n, int len, char *s1s2, char *s1t2) {
    if (len < 0) len = 0;
    if (len > n) len = n;
    for (int i = 0; i < n; ++i) {
        s1s2[i] = s[i];
        s1t2[i] = (i < len) ? s[i] : s[n - 1 - (i - len)];
    }
    s1s2[n] = '\0';
    s1t2[n] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_split_forms(const char *s, int n, int len, char *s1s2, char *s1t2)
{
    if (len < 0) len = 0;
    if (len > n) len = n;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(s + i), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(s1s2 + i), v, vl);
        i += (int)vl;
    }

    i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(len - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(s + i), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(s1t2 + i), v, vl);
        i += (int)vl;
    }

    int k = n - len;
    int j = 0;
    const ptrdiff_t neg_stride = -(ptrdiff_t)1;
    while (j < k) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(k - j));
        const uint8_t *base = (const uint8_t *)(s + (n - 1 - j));
        vuint8m8_t v = __riscv_vlse8_v_u8m8(base, neg_stride, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(s1t2 + (len + j)), v, vl);
        j += (int)vl;
    }

    s1s2[n] = '\0';
    s1t2[n] = '\0';
}
