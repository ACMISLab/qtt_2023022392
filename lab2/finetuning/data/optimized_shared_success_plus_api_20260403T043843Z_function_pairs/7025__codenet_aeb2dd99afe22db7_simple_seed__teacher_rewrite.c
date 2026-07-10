/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7025
 * Dataset record id: teacher::codenet_aeb2dd99afe22db7_simple_seed::grounded_direct_v1
 * sample_id: codenet_aeb2dd99afe22db7_simple_seed
 * split: val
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
void copy_cards(int *cards, const int *a, int p, int c) {
    for (int i = 0; i < p + c - 1; ++i) {
        cards[i] = a[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy_cards(int *cards, const int *a, int p, int c)
{
    int n = p + c - 1;
    int i = 0;
    const int32_t *src = (const int32_t *)a;
    int32_t *dst = (int32_t *)cards;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t va = __riscv_vle32_v_i32m8(src + i, vl);
        __riscv_vse32_v_i32m8(dst + i, va, vl);
        i += (int)vl;
    }
}
