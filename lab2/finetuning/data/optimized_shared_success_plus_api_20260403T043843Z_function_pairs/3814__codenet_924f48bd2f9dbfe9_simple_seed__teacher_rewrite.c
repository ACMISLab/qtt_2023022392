/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3814
 * Dataset record id: teacher::codenet_924f48bd2f9dbfe9_simple_seed::grounded_direct_v1
 * sample_id: codenet_924f48bd2f9dbfe9_simple_seed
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
void swap(int *deck, int n, int p, int c) {
    for (int i = 0; i < c && i < p - 1; ++i) {
        int tmp = deck[n - 1 - i];
        deck[n - 1 - i] = deck[n - p - i];
        deck[n - p - i] = tmp;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void swap(int *deck, int n, int p, int c)
{
    int limit = c;
    int maxc = p - 1;
    if (limit > maxc) limit = maxc;
    if (limit <= 0) return;

    int32_t *a = (int32_t *)deck + (n - limit);
    int32_t *b = (int32_t *)deck + (n - p - limit + 1);

    for (int i = 0; i < limit;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(limit - i));
        vint32m4_t va = __riscv_vle32_v_i32m4(a + i, vl);
        vint32m4_t vb = __riscv_vle32_v_i32m4(b + i, vl);
        __riscv_vse32_v_i32m4(a + i, vb, vl);
        __riscv_vse32_v_i32m4(b + i, va, vl);
        i += (int)vl;
    }
}
