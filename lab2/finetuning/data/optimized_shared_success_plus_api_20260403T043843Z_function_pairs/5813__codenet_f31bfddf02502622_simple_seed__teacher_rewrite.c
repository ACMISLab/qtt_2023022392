/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5813
 * Dataset record id: teacher::codenet_f31bfddf02502622_simple_seed::grounded_direct_v1
 * sample_id: codenet_f31bfddf02502622_simple_seed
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
int bfs(int s, int g, int n, int *d){
    int i;
    for (i = 0; i < n; ++i){
        d[i] = 2147483647;
    }
    if (s >= 0 && s < n){
        d[s] = 0;
    }
    if (g < 0 || g >= n){
        return -1;
    }
    return d[g];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int s, int g, int n, int *d)
{
    if (n > 0) {
        int32_t *dp = (int32_t *)d;
        size_t i = 0;
        size_t nn = (size_t)n;
        while (i < nn) {
            size_t vl = __riscv_vsetvl_e32m1(nn - i);
            vint32m1_t vmax = __riscv_vmv_v_x_i32m1(2147483647, vl);
            __riscv_vse32_v_i32m1(dp + i, vmax, vl);
            i += vl;
        }
    }

    if (s >= 0 && s < n) {
        d[s] = 0;
    }
    if (g < 0 || g >= n) {
        return -1;
    }
    return d[g];
}
