/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5608
 * Dataset record id: teacher::codenet_e212dc83547bfca6_simple_seed::grounded_direct_v1
 * sample_id: codenet_e212dc83547bfca6_simple_seed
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
int pad_with_leading_zeros(const char *restrict tmpStr, int L, char *restrict str) {
    int n = 0;
    for (; tmpStr[n] != '\0'; ++n) {
    }

    int pos = 0;
    for (int i = 0; i < L - n; ++i) {
        str[pos] = '0';
        ++pos;
    }
    for (int i = 0; i < n; ++i) {
        str[pos] = tmpStr[i];
        ++pos;
    }

    str[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pad_with_leading_zeros(const char *restrict tmpStr, int L, char *restrict str)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    int n = 0;
    for (; tmpStr[n] != '\0'; ++n) {
    }

    int zeros = L - n;
    if (zeros < 0) zeros = 0;

    int pos = 0;
    while (pos < zeros) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(zeros - pos));
        vuint8m8_t v0 = __riscv_vmv_v_x_u8m8((uint8_t)0x30, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(str + pos), v0, vl);
        pos += (int)vl;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(tmpStr + i), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(str + zeros + i), v, vl);
        i += (int)vl;
    }

    pos = zeros + n;
    str[pos] = '\0';
    return pos;
}
