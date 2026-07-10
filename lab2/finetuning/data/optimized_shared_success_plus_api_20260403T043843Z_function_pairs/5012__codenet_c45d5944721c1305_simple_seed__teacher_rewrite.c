/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5012
 * Dataset record id: teacher::codenet_c45d5944721c1305_simple_seed::grounded_direct_v1
 * sample_id: codenet_c45d5944721c1305_simple_seed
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
void split_reverse_parts(const char *s, int n, int len, char *t1, char *t2) {
    for (int i = 0; i < len; ++i) t1[i] = s[len - 1 - i];
    t1[len] = '\0';
    for (int i = 0; i < n - len; ++i) t2[i] = s[n - 1 - i];
    t2[n - len] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split_reverse_parts(const char *s, int n, int len, char *t1, char *t2) {
    int i = 0;

    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - i));
        const int8_t *base = (const int8_t *)s + (len - 1 - i);
        vint8m1_t v = __riscv_vlse8_v_i8m1(base, (ptrdiff_t)-1, vl);
        __riscv_vse8_v_i8m1((int8_t *)t1 + i, v, vl);
        i += (int)vl;
    }
    t1[len] = '\0';

    int m = n - len;
    i = 0;
    while (i < m) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(m - i));
        const int8_t *base = (const int8_t *)s + (n - 1 - i);
        vint8m1_t v = __riscv_vlse8_v_i8m1(base, (ptrdiff_t)-1, vl);
        __riscv_vse8_v_i8m1((int8_t *)t2 + i, v, vl);
        i += (int)vl;
    }
    t2[m] = '\0';
}
