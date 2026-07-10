/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7293
 * Dataset record id: teacher::codenet_9d16eeb8217ea3a7_simple_seed::grounded_direct_v1
 * sample_id: codenet_9d16eeb8217ea3a7_simple_seed
 * split: test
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
void rotate_card_segment(int *card, int *hozon, int c, int p) {
    for (int i = 0; i < p - 1; ++i) {
        hozon[i] = card[i];
    }
    for (int i = 0; i < c; ++i) {
        card[i] = card[i + p - 1];
    }
    for (int i = 0; i < p - 1; ++i) {
        card[c + i] = hozon[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rotate_card_segment(int *card, int *hozon, int c, int p)
{
    int n1 = p - 1;
    int shift = n1;

    int32_t *card32 = (int32_t *)card;
    int32_t *hozon32 = (int32_t *)hozon;

    for (int i = 0; i < n1;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n1 - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card32 + i), vl);
        __riscv_vse32_v_i32m1(hozon32 + i, v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < c;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card32 + shift + i), vl);
        __riscv_vse32_v_i32m1(card32 + i, v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n1;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n1 - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(hozon32 + i), vl);
        __riscv_vse32_v_i32m1(card32 + c + i, v, vl);
        i += (int)vl;
    }
}
