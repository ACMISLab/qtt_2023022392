/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2905
 * Dataset record id: teacher::codenet_6b29acb34671af3d_simple_seed::grounded_direct_v1
 * sample_id: codenet_6b29acb34671af3d_simple_seed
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
void relax_min_step(const int *src, int *t, int max_n, int step) {
    if (step <= 0 || step >= max_n) {
        return;
    }
    for (int i = step; i < max_n; ++i) {
        int candidate = src[i - step] + 1;
        if (candidate < t[i]) {
            t[i] = candidate;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_min_step(const int *src, int *t, int max_n, int step)
{
    if (step <= 0 || step >= max_n) {
        return;
    }

    if (src == t) {
        for (int i = step; i < max_n; ++i) {
            int candidate = src[i - step] + 1;
            if (candidate < t[i]) {
                t[i] = candidate;
            }
        }
        return;
    }

    int count = max_n - step;
    int j = 0;
    while (j < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));

        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(src + j), vl);
        vint32m1_t vt = __riscv_vle32_v_i32m1((const int32_t *)(t + step + j), vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vs, 1, vl);
        vint32m1_t out = __riscv_vmin_vv_i32m1(vt, vcand, vl);
        __riscv_vse32_v_i32m1((int32_t *)(t + step + j), out, vl);

        j += (int)vl;
    }
}
