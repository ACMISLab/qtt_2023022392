/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5313
 * Dataset record id: teacher::codenet_d3396c73c0265b9e_simple_seed::grounded_direct_v1
 * sample_id: codenet_d3396c73c0265b9e_simple_seed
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
int bfs(int a, int b, int e, int f, int *d) {
    int i;
    int n = e * f;
    for (i = 0; i < n; i++) {
        d[i] = 1000000000;
    }
    if (a < 0 || a >= f || b < 0 || b >= e) {
        return -1;
    }
    d[b * f + a] = 0;
    return d[b * f + a];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int a, int b, int e, int f, int *d)
{
    int n = e * f;
    int32_t *dp = (int32_t *)d;
    const int32_t fill = 1000000000;

    if (n > 0) {
        size_t i = 0;
        const size_t un = (size_t)n;
        while (i < un) {
            size_t vl = __riscv_vsetvl_e32m4(un - i);
            __riscv_vse32_v_i32m4(dp + i, __riscv_vmv_v_x_i32m4(fill, vl), vl);
            i += vl;
        }
    }

    if (a < 0 || a >= f || b < 0 || b >= e) {
        return -1;
    }

    dp[b * f + a] = 0;
    return 0;
}
