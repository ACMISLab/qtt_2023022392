/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0644
 * Dataset record id: teacher::codenet_03a69bfb612177db_simple_seed::grounded_direct_v1
 * sample_id: codenet_03a69bfb612177db_simple_seed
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
const char *reverse_string_simple(const char *restrict str, char *restrict out, int n) {
    if (n == 1) {
        return str;
    }
    for (int i = 0; i < n; ++i) {
        out[i] = str[n - 1 - i];
    }
    out[n] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
const char *reverse_string_simple(const char *restrict str, char *restrict out, int n) {
    if (n == 1) {
        return str;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        const uint8_t *base = (const uint8_t *)str + (n - 1 - i);
        vuint8m8_t v = __riscv_vlse8_v_u8m8(base, -1, vl);
        __riscv_vse8_v_u8m8((uint8_t *)out + i, v, vl);
        i += (int)vl;
    }

    out[n] = '\0';
    return out;
}
