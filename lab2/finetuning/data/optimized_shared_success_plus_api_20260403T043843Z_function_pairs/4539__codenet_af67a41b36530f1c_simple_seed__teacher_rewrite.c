/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4539
 * Dataset record id: teacher::codenet_af67a41b36530f1c_simple_seed::grounded_direct_v1
 * sample_id: codenet_af67a41b36530f1c_simple_seed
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
void rotate_hana_segment(int *hana, int *newhana, int p, int c) {
    for (int j = p; j < p + c; ++j) {
        newhana[j - p] = hana[j];
    }
    for (int j = 0; j < p; ++j) {
        newhana[c + j] = hana[j];
    }
    for (int j = 0; j < p + c; ++j) {
        hana[j] = newhana[j];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rotate_hana_segment(int *hana, int *newhana, int p, int c)
{
    int n = p + c;

    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(c - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(hana + p + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(newhana + i), v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < p; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(p - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(hana + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(newhana + c + i), v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(newhana + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(hana + i), v, vl);
        i += (int)vl;
    }
}
