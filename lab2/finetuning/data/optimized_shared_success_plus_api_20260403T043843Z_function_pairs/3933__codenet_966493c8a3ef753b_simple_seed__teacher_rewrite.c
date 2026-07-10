/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3933
 * Dataset record id: teacher::codenet_966493c8a3ef753b_simple_seed::grounded_direct_v1
 * sample_id: codenet_966493c8a3ef753b_simple_seed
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
char *f(const char *restrict s, int a, int b, char *restrict z) {
    z[0] = s[a];
    int j = 1;
    for (int i = a + 1; i <= b; ++i) {
        z[j++] = s[i];
    }
    z[j] = '\0';
    return z;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *f(const char *restrict s, int a, int b, char *restrict z)
{
    const unsigned char *src = (const unsigned char *)s + a;
    unsigned char *dst = (unsigned char *)z;

    int n = b - a + 1;
    if (n < 1) {
        n = 1;
    }

    size_t i = 0;
    while (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)n - i);
        vint8m1_t v = __riscv_vle8_v_i8m1((const int8_t *)(src + i), vl);
        __riscv_vse8_v_i8m1((int8_t *)(dst + i), v, vl);
        i += vl;
    }

    z[n] = '\0';
    return z;
}
