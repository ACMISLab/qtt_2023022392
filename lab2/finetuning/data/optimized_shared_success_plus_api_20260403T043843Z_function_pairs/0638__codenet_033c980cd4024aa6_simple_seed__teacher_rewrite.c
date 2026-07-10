/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0638
 * Dataset record id: teacher::codenet_033c980cd4024aa6_simple_seed::grounded_direct_v1
 * sample_id: codenet_033c980cd4024aa6_simple_seed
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
void move_block_to_front(int *Deck, int *tmp, int p, int c) {
    p--;
    for (int j = 0; j < c; j++) {
        tmp[j] = Deck[j + p];
    }
    for (int j = p - 1; j >= 0; j--) {
        Deck[j + c] = Deck[j];
    }
    for (int j = 0; j < c; j++) {
        Deck[j] = tmp[j];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_block_to_front(int *Deck, int *tmp, int p, int c)
{
    p--;

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(Deck + p + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(tmp + i), v, vl);
        i += (int)vl;
    }

    for (int n = p; n > 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        n -= (int)vl;
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(Deck + n), vl);
        __riscv_vse32_v_i32m1((int32_t *)(Deck + n + c), v, vl);
    }

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(Deck + i), v, vl);
        i += (int)vl;
    }
}
