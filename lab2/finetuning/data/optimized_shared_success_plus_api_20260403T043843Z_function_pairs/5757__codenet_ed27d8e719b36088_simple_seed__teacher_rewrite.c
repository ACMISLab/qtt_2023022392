/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5757
 * Dataset record id: teacher::codenet_ed27d8e719b36088_simple_seed::grounded_direct_v1
 * sample_id: codenet_ed27d8e719b36088_simple_seed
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
void split1(const char *restrict s, int n, int i, char *restrict out) {
    if (n <= 0) {
        if (n == 0) out[0] = '\0';
        return;
    }
    if (i < -1) i = -1;
    if (i >= n) i = n - 1;

    int split = n - i - 1;
    for (int k = 0; k < n; ++k) {
        int src = (k < split) ? (n - 1 - k) : (k - split);
        out[k] = s[src];
    }
    out[n] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split1(const char *restrict s, int n, int i, char *restrict out)
{
    if (n <= 0) {
        if (n == 0) out[0] = '\0';
        return;
    }
    if (i < -1) i = -1;
    if (i >= n) i = n - 1;

    const int split = n - i - 1;

    const uint8_t *suffix_end = (const uint8_t *)s + n;
    uint8_t *dst = (uint8_t *)out;

    int remaining = split;
    const uint8_t *p = suffix_end;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
        vuint8m8_t v = __riscv_vlse8_v_u8m8(p - 1, (ptrdiff_t)-1, vl);
        __riscv_vse8_v_u8m8(dst, v, vl);
        dst += vl;
        p -= vl;
        remaining -= (int)vl;
    }

    int prefix_len = i + 1;
    const uint8_t *srcp = (const uint8_t *)s;
    uint8_t *dstp = (uint8_t *)out + split;

    size_t off = 0;
    while (off < (size_t)prefix_len) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)prefix_len - off);
        vuint8m8_t v = __riscv_vle8_v_u8m8(srcp + off, vl);
        __riscv_vse8_v_u8m8(dstp + off, v, vl);
        off += vl;
    }

    out[n] = '\0';
}
