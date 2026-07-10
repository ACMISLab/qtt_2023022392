/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6191
 * Dataset record id: teacher::codenet_a9358842575e7f07_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a9358842575e7f07_simple_seed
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
int find_zero_pivot_index(const int *a, int n)
{
    int nonzero = 0;
    for (int i = 0; i < n; ++i)
    {
        nonzero += (a[i] != 0);
    }
    return (n > 0 && nonzero == 0) ? 0 : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_zero_pivot_index(const int *a, int n)
{
    if (n <= 0) return -1;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(va, 0, vl);
        if (__riscv_vfirst_m_b32(m, vl) >= 0) return -1;

        i += (int)vl;
    }

    return 0;
}
