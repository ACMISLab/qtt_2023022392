/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6833
 * Dataset record id: teacher::codenet_6251e4d380e88512_simple_seed::grounded_direct_v1
 * sample_id: codenet_6251e4d380e88512_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
void BFS(int h, int w, int ai, int aj, int *d){
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        d[i] = 2147483647;
    }
    d[ai * w + aj] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void BFS(int h, int w, int ai, int aj, int *d)
{
    int n = h * w;

    size_t i = 0;
    size_t n_u = (size_t)n;
    while (i < n_u) {
        size_t vl = __riscv_vsetvl_e32m8(n_u - i);
        vint32m8_t vfill = __riscv_vmv_v_x_i32m8(2147483647, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + i), vfill, vl);
        i += vl;
    }

    d[ai * w + aj] = 0;
}
