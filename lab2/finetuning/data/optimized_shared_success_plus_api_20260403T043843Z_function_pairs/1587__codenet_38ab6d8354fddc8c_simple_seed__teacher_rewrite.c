/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1587
 * Dataset record id: teacher::codenet_38ab6d8354fddc8c_simple_seed::grounded_direct_v1
 * sample_id: codenet_38ab6d8354fddc8c_simple_seed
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
void init_min_dist_seed(int h, int w, int startx, int starty, int *minDist, int seed_pair[2]) {
    int i;
    int total = h * w;
    for (i = 0; i < total; ++i) {
        minDist[i] = 100000000;
    }
    seed_pair[0] = 0;
    seed_pair[1] = starty * w + startx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_min_dist_seed(int h, int w, int startx, int starty, int *minDist, int seed_pair[2])
{
    int total = h * w;
    int i = 0;
    const int32_t fill = 100000000;

    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
        vint32m8_t v = __riscv_vmv_v_x_i32m8(fill, vl);
        __riscv_vse32_v_i32m8((int32_t *)(minDist + i), v, vl);
        i += (int)vl;
    }

    seed_pair[0] = 0;
    seed_pair[1] = starty * w + startx;
}
