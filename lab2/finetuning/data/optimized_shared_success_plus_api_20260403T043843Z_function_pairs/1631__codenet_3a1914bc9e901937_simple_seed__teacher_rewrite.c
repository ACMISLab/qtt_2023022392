/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1631
 * Dataset record id: teacher::codenet_3a1914bc9e901937_simple_seed::grounded_direct_v1
 * sample_id: codenet_3a1914bc9e901937_simple_seed
 * split: train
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
int bfs(int *d, int h, int w){
    int total = h * w;
    for (int i = 0; i < total; ++i){
        d[i] = 2147483647;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int *d, int h, int w)
{
    int total = h * w;
    if (total <= 0) {
        return 0;
    }

    int32_t *p = (int32_t *)d;
    size_t n = (size_t)total;

    while (n > 0) {
        size_t vl = __riscv_vsetvl_e32m8(n);
        vint32m8_t v = __riscv_vmv_v_x_i32m8(2147483647, vl);
        __riscv_vse32_v_i32m8(p, v, vl);
        p += vl;
        n -= vl;
    }

    return 0;
}
