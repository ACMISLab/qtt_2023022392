/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1101
 * Dataset record id: teacher::codenet_2716d6f211e672d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_2716d6f211e672d7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
_Bool mark_run(int sy, int sx, int count, int width, _Bool *restrict marked) {
    _Bool res = 0;
    if (count >= 3) {
        for (int x = sx; count > 0; ++x, --count) {
            marked[sy * width + x] = 1;
            res = 1;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool mark_run(int sy, int sx, int count, int width, _Bool *restrict marked)
{
    if (count < 3) {
        return 0;
    }

    uint8_t *p = (uint8_t *)(marked + (sy * width + sx));
    int n = count;

    while (n > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)n);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1(p, vone, vl);
        p += vl;
        n -= (int)vl;
    }

    return 1;
}
