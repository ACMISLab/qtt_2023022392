/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0971
 * Dataset record id: teacher::codenet_20257e04edb0e2a8_simple_seed::grounded_direct_v1
 * sample_id: codenet_20257e04edb0e2a8_simple_seed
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
void reverse_string(char *restrict s, int n) {
    int l = 0;
    int r = n - 1;
    while (l < r) {
        char t = s[l];
        s[l] = s[r];
        s[r] = t;
        ++l;
        --r;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_string(char *restrict s, int n)
{
    if (n <= 1) return;

    uint8_t *p = (uint8_t *)s;
    size_t l = 0;
    size_t r = (size_t)n;

    while (r - l > 1) {
        size_t max_pairs = (r - l) / 2;
        size_t vl = __riscv_vsetvl_e8m1(max_pairs);

        vuint8m1_t vleft = __riscv_vle8_v_u8m1((const uint8_t *)(p + l), vl);
        vuint8m1_t vright = __riscv_vlse8_v_u8m1((const uint8_t *)(p + r - 1), (ptrdiff_t)-1, vl);

        __riscv_vse8_v_u8m1((uint8_t *)(p + l), vright, vl);
        __riscv_vsse8_v_u8m1((uint8_t *)(p + r - 1), (ptrdiff_t)-1, vleft, vl);

        l += vl;
        r -= vl;
    }
}
