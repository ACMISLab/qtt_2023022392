/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5621
 * Dataset record id: teacher::codenet_e2dc72e9a5a6a71a_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2dc72e9a5a6a71a_simple_seed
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
void update_deck_tail(int *deck, const int *tmp, int n, int p, int c) {
    for (int i = 0; i < c; ++i) {
        deck[n - 1 - i] = deck[n - p - i];
    }
    for (int i = 0; i < p - 1; ++i) {
        deck[n - 1 - c - i] = tmp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_deck_tail(int *deck, const int *tmp, int n, int p, int c)
{
    if (c > 0) {
        int *src_min = deck + (n - p - (c - 1));
        int *dst_min = deck + (n - c);

        int rem = c;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            int t_start = rem - (int)vl;

            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src_min + t_start), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_min + t_start), v, vl);

            rem = t_start;
        }
    }

    int limit2 = p - 1;
    if (limit2 > 0) {
        const int32_t *tmp_32 = (const int32_t *)tmp;
        int32_t *deck_32 = (int32_t *)deck;
        long neg_stride = -(long)sizeof(int32_t);

        int i = 0;
        while (i < limit2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit2 - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(tmp_32 + i, vl);
            __riscv_vsse32_v_i32m1(deck_32 + (n - 1 - c - i), neg_stride, v, vl);
            i += (int)vl;
        }
    }
}
