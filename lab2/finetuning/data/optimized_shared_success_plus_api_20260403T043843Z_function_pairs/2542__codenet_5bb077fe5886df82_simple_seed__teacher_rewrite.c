/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2542
 * Dataset record id: teacher::codenet_5bb077fe5886df82_simple_seed::grounded_direct_v1
 * sample_id: codenet_5bb077fe5886df82_simple_seed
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
char *prefix(const char *restrict s, int n, char *restrict out) {
    for (int i = 0; i < n; ++i) {
        out[i] = s[i];
    }
    out[n] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * prefix(const char *restrict s, int n, char *restrict out)
{
    if (n > 0) {
        const unsigned char *src = (const unsigned char *)s;
        unsigned char *dst = (unsigned char *)out;
        size_t i = 0;
        size_t n_s = (size_t)n;

        while (i < n_s) {
            size_t vl = __riscv_vsetvl_e8m8(n_s - i);
            vuint8m8_t v = __riscv_vle8_v_u8m8(src + i, vl);
            __riscv_vse8_v_u8m8(dst + i, v, vl);
            i += vl;
        }
    }

    out[n] = '\0';
    return out;
}
