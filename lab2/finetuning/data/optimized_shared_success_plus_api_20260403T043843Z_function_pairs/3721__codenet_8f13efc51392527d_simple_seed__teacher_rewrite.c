/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3721
 * Dataset record id: teacher::codenet_8f13efc51392527d_simple_seed::grounded_direct_v1
 * sample_id: codenet_8f13efc51392527d_simple_seed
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
void rotate_split_string(const char *str, int n, int split, char *out) {
    if (n <= 0) return;
    split %= n;
    if (split < 0) split += n;
    for (int i = 0; i < n; ++i) {
        int src = i + split;
        if (src >= n) src -= n;
        out[i] = str[src];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rotate_split_string(const char *str, int n, int split, char *out)
{
    if (n <= 0) return;

    split %= n;
    if (split < 0) split += n;

    int len1 = n - split;
    {
        const uint8_t *src = (const uint8_t *)(str + split);
        uint8_t *dst = (uint8_t *)out;
        int rem = len1;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)rem);
            vuint8m8_t v = __riscv_vle8_v_u8m8(src, vl);
            __riscv_vse8_v_u8m8(dst, v, vl);
            src += vl;
            dst += vl;
            rem -= (int)vl;
        }
    }

    if (split) {
        const uint8_t *src = (const uint8_t *)str;
        uint8_t *dst = (uint8_t *)(out + len1);
        int rem = split;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)rem);
            vuint8m8_t v = __riscv_vle8_v_u8m8(src, vl);
            __riscv_vse8_v_u8m8(dst, v, vl);
            src += vl;
            dst += vl;
            rem -= (int)vl;
        }
    }
}
