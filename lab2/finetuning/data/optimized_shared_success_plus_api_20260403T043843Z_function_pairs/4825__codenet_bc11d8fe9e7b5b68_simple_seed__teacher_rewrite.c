/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4825
 * Dataset record id: teacher::codenet_bc11d8fe9e7b5b68_simple_seed::grounded_direct_v1
 * sample_id: codenet_bc11d8fe9e7b5b68_simple_seed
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
void DivideTrain(const char *str, int n, int split, char *left_rev, char *right) {
    if (split < 0) split = 0;
    if (split > n) split = n;
    for (int i = 0; i < n; ++i) {
        if (i < split) {
            left_rev[split - 1 - i] = str[i];
        } else {
            right[i - split] = str[i];
        }
    }
    left_rev[split] = '\0';
    right[n - split] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void DivideTrain(const char *str, int n, int split, char *left_rev, char *right)
{
    if (split < 0) split = 0;
    if (split > n) split = n;

    int left_len = split;
    int right_len = n - split;

    int i = 0;
    while (i < left_len) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(left_len - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)str + i, vl);
        __riscv_vsse8_v_u8m8((uint8_t *)left_rev + (left_len - 1 - i), (ptrdiff_t)-1, v, vl);
        i += (int)vl;
    }
    left_rev[left_len] = '\0';

    const uint8_t *src = (const uint8_t *)str + split;
    uint8_t *dst = (uint8_t *)right;

    i = 0;
    while (i < right_len) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(right_len - i));
        vuint8m8_t v = __riscv_vle8_v_u8m8(src + i, vl);
        __riscv_vse8_v_u8m8(dst + i, v, vl);
        i += (int)vl;
    }
    right[right_len] = '\0';
}
