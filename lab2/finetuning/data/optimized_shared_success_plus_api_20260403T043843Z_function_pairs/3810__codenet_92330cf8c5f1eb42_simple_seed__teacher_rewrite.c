/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3810
 * Dataset record id: teacher::codenet_92330cf8c5f1eb42_simple_seed::grounded_direct_v1
 * sample_id: codenet_92330cf8c5f1eb42_simple_seed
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
int calc(int goal, int h, int w, int *min_dist, int big_num) {
    int total = h * w;
    for (int i = 0; i < total; ++i) {
        min_dist[i] = big_num;
    }
    return goal;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(int goal, int h, int w, int *min_dist, int big_num)
{
    int total = h * w;
    if (total > 0) {
        int32_t *dst = (int32_t *)min_dist;
        const int32_t fill = (int32_t)big_num;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t v = __riscv_vmv_v_x_i32m1(fill, vl);
            __riscv_vse32_v_i32m1(dst + i, v, vl);
            i += (int)vl;
        }
    }
    return goal;
}
