/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3587
 * Dataset record id: teacher::codenet_898a118f3700fc96_simple_seed::grounded_direct_v1
 * sample_id: codenet_898a118f3700fc96_simple_seed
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
void build_split_variants(const char *str, int n, int i, char *out) {
    if (n < 0) n = 0;
    if (i < 0) i = 0;
    if (i > n) i = n;
    int left = i;
    int right = n - i;
    int stride = n + 1;
    for (int j = 0; j < n; ++j) {
        out[j] = str[j];
        out[stride + j] = str[(j < right) ? (i + j) : (j - right)];
        out[2 * stride + j] = str[(j < left) ? (left - 1 - j) : j];
        out[3 * stride + j] = str[(j < right) ? (i + j) : (left - 1 - (j - right))];
    }
    out[n] = '\0';
    out[stride + n] = '\0';
    out[2 * stride + n] = '\0';
    out[3 * stride + n] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_split_variants(const char *str, int n, int i, char *out)
{
    if (n < 0) n = 0;
    if (i < 0) i = 0;
    if (i > n) i = n;

    int left = i;
    int right = n - i;
    int stride = n + 1;

    const uint8_t *s = (const uint8_t *)str;
    uint8_t *o = (uint8_t *)out;

    {
        int len = n;
        for (int j = 0; j < len; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(len - j));
            vuint8m8_t v = __riscv_vle8_v_u8m8(s + j, vl);
            __riscv_vse8_v_u8m8(o + j, v, vl);
            j += (int)vl;
        }
    }

    {
        uint8_t *dst = o + stride;
        const uint8_t *src = s + i;
        int len = right;
        for (int j = 0; j < len; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(len - j));
            vuint8m8_t v = __riscv_vle8_v_u8m8(src + j, vl);
            __riscv_vse8_v_u8m8(dst + j, v, vl);
            j += (int)vl;
        }

        dst = o + stride + right;
        src = s;
        len = left;
        for (int j = 0; j < len; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(len - j));
            vuint8m8_t v = __riscv_vle8_v_u8m8(src + j, vl);
            __riscv_vse8_v_u8m8(dst + j, v, vl);
            j += (int)vl;
        }
    }

    {
        uint8_t *dst = o + 2 * stride;
        int len = left;
        for (int j = 0; j < len; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(len - j));
            vuint8m8_t v = __riscv_vlse8_v_u8m8(s + (left - 1 - j), (ptrdiff_t)-1, vl);
            __riscv_vse8_v_u8m8(dst + j, v, vl);
            j += (int)vl;
        }

        dst = o + 2 * stride + left;
        const uint8_t *src = s + left;
        len = right;
        for (int j = 0; j < len; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(len - j));
            vuint8m8_t v = __riscv_vle8_v_u8m8(src + j, vl);
            __riscv_vse8_v_u8m8(dst + j, v, vl);
            j += (int)vl;
        }
    }

    {
        uint8_t *dst = o + 3 * stride;
        const uint8_t *src = s + i;
        int len = right;
        for (int j = 0; j < len; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(len - j));
            vuint8m8_t v = __riscv_vle8_v_u8m8(src + j, vl);
            __riscv_vse8_v_u8m8(dst + j, v, vl);
            j += (int)vl;
        }

        dst = o + 3 * stride + right;
        len = left;
        for (int j = 0; j < len; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(len - j));
            vuint8m8_t v = __riscv_vlse8_v_u8m8(s + (left - 1 - j), (ptrdiff_t)-1, vl);
            __riscv_vse8_v_u8m8(dst + j, v, vl);
            j += (int)vl;
        }
    }

    o[n] = (uint8_t)'\0';
    o[stride + n] = (uint8_t)'\0';
    o[2 * stride + n] = (uint8_t)'\0';
    o[3 * stride + n] = (uint8_t)'\0';
}
