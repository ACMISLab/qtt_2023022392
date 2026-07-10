/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0708
 * Dataset record id: teacher::codenet_0a91600b1fdbaa31_simple_seed::grounded_direct_v1
 * sample_id: codenet_0a91600b1fdbaa31_simple_seed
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
void move_cards_prefix(int *cards, int p, int c, int *tmp, int *tmp2) {
    for (int i = 0; i < p - 1; i++) {
        tmp[i] = cards[i];
    }
    for (int i = 0; i < c; i++) {
        tmp2[i] = cards[p - 1 + i];
    }
    for (int i = 0; i < c; i++) {
        cards[i] = tmp2[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_cards_prefix(int *cards, int p, int c, int *tmp, int *tmp2)
{
    int n1 = p - 1;
    for (int i = 0; i < n1;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n1 - i));
        vint32m8_t v = __riscv_vle32_v_i32m8(cards + i, vl);
        __riscv_vse32_v_i32m8(tmp + i, v, vl);
        i += (int)vl;
    }

    int base = p - 1;
    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(c - i));
        vint32m8_t v = __riscv_vle32_v_i32m8(cards + base + i, vl);
        __riscv_vse32_v_i32m8(tmp2 + i, v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(c - i));
        vint32m8_t v = __riscv_vle32_v_i32m8(tmp2 + i, vl);
        __riscv_vse32_v_i32m8(cards + i, v, vl);
        i += (int)vl;
    }
}
