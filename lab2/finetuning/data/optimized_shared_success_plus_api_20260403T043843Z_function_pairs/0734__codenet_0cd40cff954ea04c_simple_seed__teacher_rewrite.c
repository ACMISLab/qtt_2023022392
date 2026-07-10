/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0734
 * Dataset record id: teacher::codenet_0cd40cff954ea04c_simple_seed::grounded_direct_v1
 * sample_id: codenet_0cd40cff954ea04c_simple_seed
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
void copy_cards_window(int *cards, int c, int p)
{
    for (int i = 0; i < c; ++i) {
        cards[i] = cards[p - 1 + i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy_cards_window(int *cards, int c, int p)
{
    if (c <= 0) {
        return;
    }

    const int32_t *src = (const int32_t *)(const void *)(cards + (p - 1));
    int32_t *dst = (int32_t *)(void *)cards;
    size_t i = 0;
    size_t n = (size_t)c;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(src + i, vl);
        __riscv_vse32_v_i32m1(dst + i, v, vl);
        i += vl;
    }
}
