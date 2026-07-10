/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3929
 * Dataset record id: teacher::codenet_9634445c3d18c97a_simple_seed::grounded_direct_v1
 * sample_id: codenet_9634445c3d18c97a_simple_seed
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
char *osplit(const char *restrict s, char *restrict temp, int n, int i) {
    if (i < 0) i = 0;
    if (i > n) i = n;

    int k = 0;
    for (int j = i; j < n; ++j) {
        temp[k++] = s[j];
    }
    for (int j = 0; j < i; ++j) {
        temp[k++] = s[j];
    }
    temp[k] = '\0';
    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * osplit(const char *restrict s, char *restrict temp, int n, int i)
{
    if (i < 0) i = 0;
    if (i > n) i = n;

    int k = 0;

    int len1 = n - i;
    if (len1 > 0) {
        const uint8_t *src = (const uint8_t *)(s + i);
        uint8_t *dst = (uint8_t *)(temp + k);
        size_t remaining = (size_t)len1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t v = __riscv_vle8_v_u8m8(src, vl);
            __riscv_vse8_v_u8m8(dst, v, vl);
            src += vl;
            dst += vl;
            remaining -= vl;
        }

        k += len1;
    }

    int len2 = i;
    if (len2 > 0) {
        const uint8_t *src = (const uint8_t *)s;
        uint8_t *dst = (uint8_t *)(temp + k);
        size_t remaining = (size_t)len2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t v = __riscv_vle8_v_u8m8(src, vl);
            __riscv_vse8_v_u8m8(dst, v, vl);
            src += vl;
            dst += vl;
            remaining -= vl;
        }

        k += len2;
    }

    temp[k] = '\0';
    return temp;
}
