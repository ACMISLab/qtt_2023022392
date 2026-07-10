/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3715
 * Dataset record id: teacher::codenet_8ebd99ca74695e4e_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ebd99ca74695e4e_simple_seed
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
void shift_card_segment(int *card, int c, int p, int *hozon) {
    for (int i = 0; i < p - 1; ++i) {
        hozon[i] = card[i];
    }
    for (int i = 0; i < c; ++i) {
        card[i] = card[i + p - 1];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shift_card_segment(int *card, int c, int p, int *hozon)
{
    const int offset = p - 1;
    const int hozon_len = offset;
    if (hozon_len > 0) {
        for (int i = 0; i < hozon_len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(hozon_len - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(hozon + i), v, vl);
            i += (int)vl;
        }
    }

    if (c > 0) {
        for (int i = 0; i < c; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card + i + offset), vl);
            __riscv_vse32_v_i32m1((int32_t *)(card + i), v, vl);
            i += (int)vl;
        }
    }
}
