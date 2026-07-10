/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6147
 * Dataset record id: teacher::codenet_8bdfb52a9219c3f1_simple_seed::whitelist_strict_v1
 * sample_id: codenet_8bdfb52a9219c3f1_simple_seed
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
int bsplit(const char *restrict s, int n, int i, char *restrict out) {
    if (i < 0) i = 0;
    if (i > n) i = n;

    int k = 0;
    for (int j = i - 1; j >= 0; --j) {
        out[k++] = s[j];
    }
    for (int j = n - 1; j >= i; --j) {
        out[k++] = s[j];
    }
    out[k] = '\0';
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bsplit(const char *restrict s, int n, int i, char *restrict out)
{
    if (n <= 0) {
        out[0] = '\0';
        return 0;
    }

    if (i < 0) i = 0;
    if (i > n) i = n;

    int k = 0;

    {
        int len = i;
        const unsigned char *src = (const unsigned char *)s + len - 1;
        unsigned char *dst = (unsigned char *)out;

        while (len > 0) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)len);
            vuint8m1_t v = __riscv_vlse8_v_u8m1(src, (ptrdiff_t)-1, vl);
            __riscv_vse8_v_u8m1(dst, v, vl);
            src -= vl;
            dst += vl;
            len -= (int)vl;
        }
        k = i;
    }

    {
        int len = n - i;
        const unsigned char *src = (const unsigned char *)s + n - 1;
        unsigned char *dst = (unsigned char *)out + k;

        while (len > 0) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)len);
            vuint8m1_t v = __riscv_vlse8_v_u8m1(src, (ptrdiff_t)-1, vl);
            __riscv_vse8_v_u8m1(dst, v, vl);
            src -= vl;
            dst += vl;
            len -= (int)vl;
        }
        k = n;
    }

    out[k] = '\0';
    return k;
}
