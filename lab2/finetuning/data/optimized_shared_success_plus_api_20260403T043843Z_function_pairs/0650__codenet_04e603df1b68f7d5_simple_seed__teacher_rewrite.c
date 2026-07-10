/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0650
 * Dataset record id: teacher::codenet_04e603df1b68f7d5_simple_seed::grounded_direct_v1
 * sample_id: codenet_04e603df1b68f7d5_simple_seed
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
void reverse(char *restrict str, int s, int g) {
    for (int i = s; i < s + g - i; ++i) {
        int j = s + g - i;
        char tmp = str[i];
        str[i] = str[j];
        str[j] = tmp;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse(char *restrict str, int s, int g)
{
    char *left = str + s;
    char *right = str + g;
    if (left >= right) return;

    size_t half = ((size_t)(right - left + 1)) >> 1;
    while (half) {
        size_t vl = __riscv_vsetvl_e8m8(half);

        vuint8m8_t vL = __riscv_vle8_v_u8m8((const uint8_t *)left, vl);
        vuint8m8_t vR = __riscv_vlse8_v_u8m8((const uint8_t *)right, (ptrdiff_t)-1, vl);

        __riscv_vsse8_v_u8m8((uint8_t *)right, (ptrdiff_t)-1, vL, vl);
        __riscv_vse8_v_u8m8((uint8_t *)left, vR, vl);

        left += (ptrdiff_t)vl;
        right -= (ptrdiff_t)vl;
        half -= vl;
    }
}
