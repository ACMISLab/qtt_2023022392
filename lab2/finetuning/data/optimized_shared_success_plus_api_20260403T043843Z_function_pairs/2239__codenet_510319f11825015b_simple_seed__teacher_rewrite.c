/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2239
 * Dataset record id: teacher::codenet_510319f11825015b_simple_seed::grounded_direct_v1
 * sample_id: codenet_510319f11825015b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void init_maps_diagonal(int *maps, int m, int inf) {
    int n = m + 1;
    for (int idx = 0; idx < n * n; ++idx) {
        int i = idx / n;
        int j = idx % n;
        *(maps + idx) = (i == j) ? 0 : inf;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_maps_diagonal(int *maps, int m, int inf)
{
    int n = m + 1;

    if (n > 0) {
        int total = n * n;
        if (total > 0) {
            int idx = 0;
            while (idx < total) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
                vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
                __riscv_vse32_v_i32m1((int32_t *)(maps + idx), vfill, vl);
                idx += (int)vl;
            }

            ptrdiff_t stride_bytes = (ptrdiff_t)(n + 1) * (ptrdiff_t)sizeof(int32_t);
            int k = 0;
            while (k < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(maps + k * n + k), stride_bytes, vzero, vl);
                k += (int)vl;
            }
            return;
        }
    }

    {
        int total = n * n;
        for (int idx = 0; idx < total; ++idx) {
            int i = idx / n;
            int j = idx % n;
            maps[idx] = (i == j) ? 0 : inf;
        }
    }
}
