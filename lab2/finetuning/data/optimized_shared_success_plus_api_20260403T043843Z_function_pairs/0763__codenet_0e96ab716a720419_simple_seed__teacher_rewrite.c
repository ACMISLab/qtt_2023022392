/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0763
 * Dataset record id: teacher::codenet_0e96ab716a720419_simple_seed::grounded_direct_v1
 * sample_id: codenet_0e96ab716a720419_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int bfs(int t, int w, int h, int inf, const int (*v)[2], int *d) {
    int i;
    for (i = 0; i < w * h; ++i) {
        d[i] = inf;
    }
    d[v[t][0] * w + v[t][1]] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int t, int w, int h, int inf, const int (*v)[2], int *d)
{
    int n = w * h;
    if (n > 0) {
        size_t remaining = (size_t)n;
        int32_t *p = (int32_t *)d;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t vinf = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
            __riscv_vse32_v_i32m8(p, vinf, vl);
            p += vl;
            remaining -= vl;
        }
    }

    d[v[t][0] * w + v[t][1]] = 0;
    return 0;
}
