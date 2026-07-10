/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2040
 * Dataset record id: teacher::codenet_498c9a950ac78cc7_simple_seed::grounded_direct_v1
 * sample_id: codenet_498c9a950ac78cc7_simple_seed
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
int bfs(int h, int w, int sx, int sy, int *d, int hinf) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            d[i * w + j] = hinf;
        }
    }
    d[sx * w + sy] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int h, int w, int sx, int sy, int *d, int hinf)
{
    if (h > 0 && w > 0) {
        int total = h * w;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)hinf, vl);
            __riscv_vse32_v_i32m1((int32_t *)(d + i), v, vl);
            i += (int)vl;
        }
    }

    d[sx * w + sy] = 0;
    return 0;
}
