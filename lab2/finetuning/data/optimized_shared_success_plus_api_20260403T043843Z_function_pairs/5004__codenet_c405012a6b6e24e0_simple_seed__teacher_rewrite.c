/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5004
 * Dataset record id: teacher::codenet_c405012a6b6e24e0_simple_seed::grounded_direct_v1
 * sample_id: codenet_c405012a6b6e24e0_simple_seed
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
char *suffix(const char *restrict s, int n, char *restrict ret) {
    int len = 0;
    while (s[len] != '\0') {
        ++len;
    }
    int m = n > 0 ? n : 0;
    for (int i = 0; i < m; ++i) {
        ret[i] = s[len - 1 - i];
    }
    ret[m] = '\0';
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * suffix(const char *restrict s, int n, char *restrict ret)
{
    int len = 0;
    while (s[len] != '\0') {
        ++len;
    }

    int m = n > 0 ? n : 0;

    const long neg_byte_stride = -1;
    int i = 0;
    while (i < m) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(m - i));
        const uint8_t *base = (const uint8_t *)s + (size_t)len - 1u - (size_t)i;
        vuint8m1_t v = __riscv_vlse8_v_u8m1(base, neg_byte_stride, vl);
        __riscv_vse8_v_u8m1((uint8_t *)ret + (size_t)i, v, vl);
        i += (int)vl;
    }

    ret[m] = '\0';
    return ret;
}
