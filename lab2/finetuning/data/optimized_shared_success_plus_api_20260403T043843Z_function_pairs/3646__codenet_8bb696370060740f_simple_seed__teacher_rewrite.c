/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3646
 * Dataset record id: teacher::codenet_8bb696370060740f_simple_seed::grounded_direct_v1
 * sample_id: codenet_8bb696370060740f_simple_seed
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
void split_at_index(const char *restrict str, int n, int i, char *restrict str1, char *restrict str2) {
    for (int j = 0; j < i; ++j) {
        str1[j] = str[j];
    }
    for (int j = i; j < n; ++j) {
        str2[j - i] = str[j];
    }
    str1[i] = '\0';
    str2[n - i] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split_at_index(const char *restrict str, int n, int i, char *restrict str1, char *restrict str2)
{
    int j = 0;
    while (j < i) {
        const size_t vl = __riscv_vsetvl_e8m8((size_t)(i - j));
        const vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(str + j), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(str1 + j), v, vl);
        j += (int)vl;
    }

    const int len2 = n - i;
    j = 0;
    while (j < len2) {
        const size_t vl = __riscv_vsetvl_e8m8((size_t)(len2 - j));
        const vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(str + i + j), vl);
        __riscv_vse8_v_u8m8((uint8_t *)(str2 + j), v, vl);
        j += (int)vl;
    }

    str1[i] = '\0';
    str2[len2] = '\0';
}
