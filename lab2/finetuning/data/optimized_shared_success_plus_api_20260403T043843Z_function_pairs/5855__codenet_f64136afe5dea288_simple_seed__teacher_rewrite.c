/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5855
 * Dataset record id: teacher::codenet_f64136afe5dea288_simple_seed::grounded_direct_v1
 * sample_id: codenet_f64136afe5dea288_simple_seed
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
void fill_cards(int *cards, const int *tmp2, const int *tmp, int c, int p) {
    for (int i = 0; i < c; ++i) {
        cards[i] = tmp2[i];
    }
    for (int i = 0; i < p - 1; ++i) {
        cards[i + c] = tmp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_cards(int *cards, const int *tmp2, const int *tmp, int c, int p)
{
    if (c > 0) {
        size_t n = (size_t)c;
        size_t i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(tmp2 + i), vl);
            __riscv_vse32_v_i32m8((int32_t *)(cards + i), v, vl);
            i += vl;
        }
    }

    int n2 = p - 1;
    if (n2 > 0) {
        size_t n = (size_t)n2;
        int *dst = cards + c;
        size_t i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8(n - i);
            vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(tmp + i), vl);
            __riscv_vse32_v_i32m8((int32_t *)(dst + i), v, vl);
            i += vl;
        }
    }
}
