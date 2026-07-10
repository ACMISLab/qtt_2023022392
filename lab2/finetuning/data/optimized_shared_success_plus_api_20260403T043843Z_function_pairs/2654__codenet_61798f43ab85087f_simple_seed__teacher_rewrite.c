/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2654
 * Dataset record id: teacher::codenet_61798f43ab85087f_simple_seed::grounded_direct_v1
 * sample_id: codenet_61798f43ab85087f_simple_seed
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
void simple_seed(int *cards, const int *tmp, int c, int p) {
    int i;
    for (i = 0; i < c; ++i) {
        cards[i + 1] = tmp[p + i];
    }
    for (i = 1; i < p; ++i) {
        cards[c + i] = tmp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *cards, const int *tmp, int c, int p)
{
    int i = 0;
    for (; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(c - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(tmp + p + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(cards + 1 + i), v, vl);
        i += (int)vl;
    }

    int n2 = p - 1;
    int j = 0;
    for (; j < n2; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n2 - j));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(tmp + 1 + j), vl);
        __riscv_vse32_v_i32m8((int32_t *)(cards + c + 1 + j), v, vl);
        j += (int)vl;
    }
}
