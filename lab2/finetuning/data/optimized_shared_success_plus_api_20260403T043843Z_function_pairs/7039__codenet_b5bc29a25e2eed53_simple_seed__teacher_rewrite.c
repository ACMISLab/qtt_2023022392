/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7039
 * Dataset record id: teacher::codenet_b5bc29a25e2eed53_simple_seed::grounded_direct_v1
 * sample_id: codenet_b5bc29a25e2eed53_simple_seed
 * split: val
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
char *rsplit1(const char *restrict s, int n, int i, char *restrict out) {
    for (int j = 0; j < n; ++j) {
        int src = (j < i) ? (i - 1 - j) : j;
        out[j] = s[src];
    }
    out[n] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * rsplit1(const char *restrict s, int n, int i, char *restrict out)
{
    if (i > 0) {
        int prefix_end = (i < n) ? i : n;
        for (int j = 0; j < prefix_end; ++j) {
            int src = i - 1 - j;
            out[j] = s[src];
        }
    }

    {
        int j = (i > 0) ? i : 0;
        if (j < n) {
            const unsigned char *sp = (const unsigned char *)s + (size_t)j;
            unsigned char *dp = (unsigned char *)out + (size_t)j;
            int remaining = n - j;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t v = __riscv_vle8_v_u8m1(sp, vl);
                __riscv_vse8_v_u8m1(dp, v, vl);
                sp += vl;
                dp += vl;
                remaining -= (int)vl;
            }
        }
    }

    out[n] = '\0';
    return out;
}
