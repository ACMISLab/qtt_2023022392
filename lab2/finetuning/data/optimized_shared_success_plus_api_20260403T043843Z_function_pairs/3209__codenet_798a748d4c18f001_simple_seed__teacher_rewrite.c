/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3209
 * Dataset record id: teacher::codenet_798a748d4c18f001_simple_seed::grounded_direct_v1
 * sample_id: codenet_798a748d4c18f001_simple_seed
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
void reverse_string_inplace(char *s, int n) {
    for (int i = 0; i < n / 2; ++i) {
        char t = s[i];
        s[i] = s[n - 1 - i];
        s[n - 1 - i] = t;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_string_inplace(char *s, int n)
{
    if (n <= 1) return;

    int half = n >> 1;
    int i = 0;
    while (i < half) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(half - i));

        uint8_t *left = (uint8_t *)(s + i);
        uint8_t *right = (uint8_t *)(s + (n - 1 - i));

        vuint8m1_t vL = __riscv_vle8_v_u8m1(left, vl);
        vuint8m1_t vR = __riscv_vlse8_v_u8m1((const uint8_t *)right, (ptrdiff_t)-1, vl);

        __riscv_vse8_v_u8m1(left, vR, vl);
        __riscv_vsse8_v_u8m1(right, (ptrdiff_t)-1, vL, vl);

        i += (int)vl;
    }
}
