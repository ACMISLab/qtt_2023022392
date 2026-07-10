/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5375
 * Dataset record id: teacher::codenet_d5b6970726f0e3f9_simple_seed::grounded_direct_v1
 * sample_id: codenet_d5b6970726f0e3f9_simple_seed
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
void rotate_prefix(int *deck, int *t, int e, int s) {
    for (int i = 0; i < e; i++) {
        t[i] = deck[i];
    }
    for (int i = 0; i < s; i++) {
        deck[i - s + e] = t[i];
    }
    for (int i = 0; i < e - s; i++) {
        deck[i] = t[i + s];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rotate_prefix(int *deck, int *t, int e, int s)
{
    int i = 0;
    while (i < e) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(e - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(deck + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(t + i), v, vl);
        i += (int)vl;
    }

    int *dst_tail = deck + (e - s);
    i = 0;
    while (i < s) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(s - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(t + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst_tail + i), v, vl);
        i += (int)vl;
    }

    int n = e - s;
    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(t + s + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(deck + i), v, vl);
        i += (int)vl;
    }
}
