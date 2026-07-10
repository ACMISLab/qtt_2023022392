/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0655
 * Dataset record id: teacher::codenet_05242c13a0f19756_simple_seed::grounded_direct_v1
 * sample_id: codenet_05242c13a0f19756_simple_seed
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
void byeFront(const char *str, char *ans) {
    ans[0] = '\0';
    for (int i = 1; str[i - 1] != '\0'; ++i) {
        ans[i - 1] = str[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void byeFront(const char *str, char *ans)
{
    ans[0] = '\0';

    size_t len = 0;
    while (str[len] != '\0') {
        ++len;
    }
    if (len == 0) {
        return;
    }

    const unsigned char *src = (const unsigned char *)str + 1;
    unsigned char *dst = (unsigned char *)ans;
    size_t n = len;

    if (dst > src && (size_t)(dst - src) < n) {
        for (size_t i = 0; i < n; ++i) {
            dst[i] = src[i];
        }
        return;
    }

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8(n - i);
        vuint8m8_t v = __riscv_vle8_v_u8m8(src + i, vl);
        __riscv_vse8_v_u8m8(dst + i, v, vl);
        i += vl;
    }
}
