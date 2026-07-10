/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3672
 * Dataset record id: teacher::codenet_8cb2b8bd83c6f6ba_simple_seed::grounded_direct_v1
 * sample_id: codenet_8cb2b8bd83c6f6ba_simple_seed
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
void simple_card_step(int *card, int *card_size, int *s2, int *s2_size, int c, int p) {
    for (int i = 0; i < c; ++i) {
        s2[*s2_size] = card[*card_size - 1];
        (*s2_size)++;
        (*card_size)--;
    }
    for (int i = 0; i < p - 1; ++i) {
        card[*card_size] = s2[*s2_size - 1];
        (*card_size)++;
        (*s2_size)--;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_card_step(int *card, int *card_size, int *s2, int *s2_size, int c, int p)
{
    int cs = *card_size;
    int ss = *s2_size;

    int remaining = c;
    if (remaining > 0) {
        const ptrdiff_t stride = -(ptrdiff_t)sizeof(int32_t);
        const int32_t *srcp = (const int32_t *)(card + (cs - 1));
        int32_t *dstp = (int32_t *)(s2 + ss);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vlse32_v_i32m1(srcp, stride, vl);
            __riscv_vse32_v_i32m1(dstp, v, vl);

            srcp -= (ptrdiff_t)vl;
            dstp += (ptrdiff_t)vl;
            ss += (int)vl;
            cs -= (int)vl;
            remaining -= (int)vl;
        }
    }

    int moves = p - 1;
    if (moves > 0) {
        const ptrdiff_t stride = -(ptrdiff_t)sizeof(int32_t);
        const int32_t *srcp = (const int32_t *)(s2 + (ss - 1));
        int32_t *dstp = (int32_t *)(card + cs);

        while (moves > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)moves);
            vint32m1_t v = __riscv_vlse32_v_i32m1(srcp, stride, vl);
            __riscv_vse32_v_i32m1(dstp, v, vl);

            srcp -= (ptrdiff_t)vl;
            dstp += (ptrdiff_t)vl;
            cs += (int)vl;
            ss -= (int)vl;
            moves -= (int)vl;
        }
    }

    *card_size = cs;
    *s2_size = ss;
}
