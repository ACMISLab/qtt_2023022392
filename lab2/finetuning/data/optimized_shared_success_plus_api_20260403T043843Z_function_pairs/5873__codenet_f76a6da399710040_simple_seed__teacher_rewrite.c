/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5873
 * Dataset record id: teacher::codenet_f76a6da399710040_simple_seed::grounded_direct_v1
 * sample_id: codenet_f76a6da399710040_simple_seed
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
void init_distance_matrix(int k, int *d) {
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            d[i * k + j] = 2147483647 / 3;
        }
    }
    for (int i = 0; i < k; ++i) {
        d[i * k + i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_matrix(int k, int *d)
{
    if (k <= 0) {
        return;
    }

    int32_t *dp = (int32_t *)d;
    const int32_t fill = (int32_t)(2147483647 / 3);
    size_t total = (size_t)k * (size_t)k;

    for (size_t idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m1(total - idx);
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1(fill, vl);
        __riscv_vse32_v_i32m1(dp + idx, vfill, vl);
        idx += vl;
    }

    const size_t k_sz = (size_t)k;
    const ptrdiff_t diag_stride_bytes = (ptrdiff_t)((k_sz + 1u) * sizeof(int32_t));
    for (size_t diag = 0; diag < k_sz; ) {
        size_t vl = __riscv_vsetvl_e32m1(k_sz - diag);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(dp + diag * (k_sz + 1u), diag_stride_bytes, vzero, vl);
        diag += vl;
    }
}
