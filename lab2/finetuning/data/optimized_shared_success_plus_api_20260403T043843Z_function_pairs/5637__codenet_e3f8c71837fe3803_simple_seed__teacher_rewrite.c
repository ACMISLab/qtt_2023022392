/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5637
 * Dataset record id: teacher::codenet_e3f8c71837fe3803_simple_seed::grounded_direct_v1
 * sample_id: codenet_e3f8c71837fe3803_simple_seed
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
void bfs_init(int *d, int n, int start, int inf) {
    int i;
    for (i = 0; i < n; ++i) {
        d[i] = inf;
    }
    d[start] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bfs_init(int *d, int n, int start, int inf)
{
    int32_t *dp = (int32_t *)d;
    const int32_t vinf = (int32_t)inf;

    int remaining = n;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1(vinf, vl);
        __riscv_vse32_v_i32m1(dp, vfill, vl);
        dp += vl;
        remaining -= (int)vl;
    }

    d[start] = 0;
}
