/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6911
 * Dataset record id: teacher::codenet_7f07647964f44a41_simple_seed::grounded_direct_v1
 * sample_id: codenet_7f07647964f44a41_simple_seed
 * split: val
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
void rotate_copy(const char *src, char *dst, int n, int shift) {
    if (n <= 0) return;
    int k = shift % n;
    if (k < 0) k += n;
    for (int i = 0; i < n; ++i) {
        int idx = i + k;
        idx -= (idx >= n) * n;
        dst[i] = src[idx];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rotate_copy(const char *src, char *dst, int n, int shift)
{
    if (n <= 0) return;

    int k = shift % n;
    if (k < 0) k += n;

    const char *src_end = src + n;
    char *dst_end = dst + n;
    if ((dst >= src && dst < src_end) || (src >= dst && src < dst_end)) {
        for (int i = 0; i < n; ++i) {
            int idx = i + k;
            idx -= (idx >= n) * n;
            dst[i] = src[idx];
        }
        return;
    }

    int first_len = n - k;
    int second_len = k;

    const char *sp = src + k;
    char *dp = dst;
    int len = first_len;

    for (int seg = 0; seg < 2; ++seg) {
        int remaining = len;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
            vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)sp, vl);
            __riscv_vse8_v_u8m8((uint8_t *)dp, v, vl);
            sp += vl;
            dp += vl;
            remaining -= (int)vl;
        }

        sp = src;
        len = second_len;
    }
}
