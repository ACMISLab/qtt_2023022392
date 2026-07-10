/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5610
 * Dataset record id: teacher::codenet_e2203e6e79fff308_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2203e6e79fff308_simple_seed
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
void shift_cards_right(int *cards, const int *temp, int n, int c) {
    for (int i = n - c - 1; i >= 0; --i) {
        cards[i + c] = cards[i];
    }
    for (int i = 0; i < c; i++) {
        cards[i] = temp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shift_cards_right(int *cards, const int *temp, int n, int c)
{
    int len = n - c;
    for (int i = len; i > 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)i);
        i -= (int)vl;
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(cards + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(cards + i + c), v, vl);
    }

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(temp + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(cards + i), v, vl);
        i += (int)vl;
    }
}
