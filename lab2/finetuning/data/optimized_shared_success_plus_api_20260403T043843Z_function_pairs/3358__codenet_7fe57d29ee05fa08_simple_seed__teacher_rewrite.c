/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3358
 * Dataset record id: teacher::codenet_7fe57d29ee05fa08_simple_seed::grounded_direct_v1
 * sample_id: codenet_7fe57d29ee05fa08_simple_seed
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
int rotate_cards(int *cards, int *t_cards, int c, int p)
{
    for (int i = 0; i < p - 1; ++i)
        t_cards[i] = cards[i];
    for (int i = 0; i < c; ++i)
        cards[i] = cards[p - 1 + i];
    for (int i = 0; i < p - 1; ++i)
        cards[c + i] = t_cards[i];
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rotate_cards(int *cards, int *t_cards, int c, int p)
{
    int n1 = p - 1;

    if (n1 > 0) {
        int i = 0;
        while (i < n1) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n1 - i));
            vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(cards + i), vl);
            __riscv_vse32_v_i32m4((int32_t *)(t_cards + i), v, vl);
            i += (int)vl;
        }
    }

    if (c > 0) {
        int off = p - 1;
        if (off != 0) {
            int i = 0;
            while (i < c) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(c - i));
                vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(cards + off + i), vl);
                __riscv_vse32_v_i32m4((int32_t *)(cards + i), v, vl);
                i += (int)vl;
            }
        }
    }

    if (n1 > 0) {
        int i = 0;
        while (i < n1) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n1 - i));
            vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(t_cards + i), vl);
            __riscv_vse32_v_i32m4((int32_t *)(cards + c + i), v, vl);
            i += (int)vl;
        }
    }

    return 0;
}
