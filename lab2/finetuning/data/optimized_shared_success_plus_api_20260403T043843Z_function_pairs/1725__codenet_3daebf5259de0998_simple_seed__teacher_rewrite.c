/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1725
 * Dataset record id: teacher::codenet_3daebf5259de0998_simple_seed::grounded_direct_v1
 * sample_id: codenet_3daebf5259de0998_simple_seed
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
char *reverse_string(char *restrict str, int n)
{
    for (int i = 0; i < n / 2; ++i) {
        char c = str[i];
        str[i] = str[n - i - 1];
        str[n - i - 1] = c;
    }
    return str;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *reverse_string(char *restrict str, int n)
{
    if (n <= 1) {
        return str;
    }

    int left = 0;
    int right = n;
    unsigned char *base = (unsigned char *)str;
    const ptrdiff_t stride = (ptrdiff_t)-1;

    while (right - left > 1) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)((right - left) >> 1));

        vuint8m8_t vleft = __riscv_vle8_v_u8m8(base + left, vl);
        vuint8m8_t vright = __riscv_vlse8_v_u8m8(base + right - 1, stride, vl);

        __riscv_vse8_v_u8m8(base + left, vright, vl);
        __riscv_vsse8_v_u8m8(base + right - 1, stride, vleft, vl);

        left += (int)vl;
        right -= (int)vl;
    }

    return str;
}
