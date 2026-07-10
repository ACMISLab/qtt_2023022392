/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1666
 * Dataset record id: teacher::codenet_3b7e916eed37d8f3_simple_seed::grounded_direct_v1
 * sample_id: codenet_3b7e916eed37d8f3_simple_seed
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
int init_min_dist(int *minDist, int h, int w, int startx, int starty)
{
    int i;
    int total = h * w;
    int start = starty * w + startx;
    for (i = 0; i < total; ++i) {
        minDist[i] = 100000000;
    }
    minDist[start] = 0;
    return start;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_min_dist(int *minDist, int h, int w, int startx, int starty)
{
    int total = h * w;
    int start = starty * w + startx;

    if (total > 0) {
        int32_t *base = (int32_t *)minDist;
        size_t n = (size_t)total;
        size_t i = 0;

        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - i);
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)100000000, vl);
            __riscv_vse32_v_i32m1(base + i, v, vl);
            i += vl;
        }
    }

    minDist[start] = 0;
    return start;
}
