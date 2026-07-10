/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6675
 * Dataset record id: teacher::codenet_1b7d00dceb8cdeb9_simple_seed::grounded_direct_v1
 * sample_id: codenet_1b7d00dceb8cdeb9_simple_seed
 * split: val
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
int init_distance_and_seed(int *d, int w, int h, int inf, int sw, int sh) {
    int i;
    int total = w * h;
    for (i = 0; i < total; ++i) {
        d[i] = inf;
    }
    return (sw - 1) * h + (sh - 1);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_distance_and_seed(int *d, int w, int h, int inf, int sw, int sh)
{
    int total = w * h;
    if (total > 0) {
        size_t remaining = (size_t)total;
        int *ptr = d;

        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t vinf = __riscv_vmv_v_x_i32m8(inf, vl);
            __riscv_vse32_v_i32m8((int32_t *)ptr, vinf, vl);
            ptr += vl;
            remaining -= vl;
        }
    }

    return (sw - 1) * h + (sh - 1);
}
