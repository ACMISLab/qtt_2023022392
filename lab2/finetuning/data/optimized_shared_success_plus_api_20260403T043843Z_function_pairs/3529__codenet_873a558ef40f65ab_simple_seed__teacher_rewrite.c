/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3529
 * Dataset record id: teacher::codenet_873a558ef40f65ab_simple_seed::grounded_direct_v1
 * sample_id: codenet_873a558ef40f65ab_simple_seed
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
int move(int p, int w, int h, const int *cheese_xy, int *count){
    int i;
    int total = w * h;
    for (i = 0; i < total; ++i) {
        count[i] = 1000000000;
    }
    count[cheese_xy[p * 2] * h + cheese_xy[p * 2 + 1]] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int move(int p, int w, int h, const int *cheese_xy, int *count)
{
    int i;
    int total = w * h;

    if (total > 0) {
        int32_t *dst = (int32_t *)count;
        size_t remaining = (size_t)total;
        size_t vlmax = __riscv_vsetvl_e32m8(remaining);
        vint32m8_t fill = __riscv_vmv_v_x_i32m8((int32_t)1000000000, vlmax);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            __riscv_vse32_v_i32m8(dst, fill, vl);
            dst += vl;
            remaining -= vl;
        }
    }

    i = cheese_xy[p * 2] * h + cheese_xy[p * 2 + 1];
    count[i] = 0;
    return 0;
}
