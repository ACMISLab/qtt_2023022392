/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3736
 * Dataset record id: teacher::codenet_8fd113dedf25e6ba_simple_seed::grounded_direct_v1
 * sample_id: codenet_8fd113dedf25e6ba_simple_seed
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
int bfs(int sx, int sy, int h, int w, int *d){
    int n = h * w;
    for(int i = 0; i < n; ++i){
        d[i] = 2147483647;
    }
    if(sx < 0 || sx >= h || sy < 0 || sy >= w){
        return -1;
    }
    d[sx * w + sy] = 0;
    return d[sx * w + sy];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int sx, int sy, int h, int w, int *d)
{
    const int32_t inf = 2147483647;
    int n = h * w;
    if (n > 0) {
        int32_t *d32 = (int32_t *)d;
        size_t i = 0;
        size_t nn = (size_t)n;
        while (i < nn) {
            size_t vl = __riscv_vsetvl_e32m1(nn - i);
            vint32m1_t v = __riscv_vmv_v_x_i32m1(inf, vl);
            __riscv_vse32_v_i32m1(d32 + i, v, vl);
            i += vl;
        }
    }

    if (sx < 0 || sx >= h || sy < 0 || sy >= w) {
        return -1;
    }

    int idx = sx * w + sy;
    d[idx] = 0;
    return 0;
}
