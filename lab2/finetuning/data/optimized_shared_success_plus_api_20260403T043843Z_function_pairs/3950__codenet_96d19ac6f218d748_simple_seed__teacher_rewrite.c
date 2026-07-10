/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3950
 * Dataset record id: teacher::codenet_96d19ac6f218d748_simple_seed::grounded_direct_v1
 * sample_id: codenet_96d19ac6f218d748_simple_seed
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
void shuffle(int p, int c, int n, int *cards, int *tmp) {
    int i;
    for (i = 1; i <= n; ++i) {
        tmp[i] = cards[i];
    }
    for (i = 0; i < c; ++i) {
        cards[i + 1] = tmp[p + i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shuffle(int p, int c, int n, int *cards, int *tmp)
{
    int i = 1;
    for (; i <= n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i + 1));
        vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(cards + i), vl);
        __riscv_vse32_v_i32m4((int32_t *)(tmp + i), v, vl);
        i += (int)vl;
    }

    i = 0;
    for (; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(c - i));
        vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(tmp + p + i), vl);
        __riscv_vse32_v_i32m4((int32_t *)(cards + 1 + i), v, vl);
        i += (int)vl;
    }
}
