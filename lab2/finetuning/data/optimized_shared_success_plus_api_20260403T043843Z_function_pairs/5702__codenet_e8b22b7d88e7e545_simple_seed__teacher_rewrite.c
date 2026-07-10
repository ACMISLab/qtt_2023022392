/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5702
 * Dataset record id: teacher::codenet_e8b22b7d88e7e545_simple_seed::grounded_direct_v1
 * sample_id: codenet_e8b22b7d88e7e545_simple_seed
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
int init_distance_seed(int *d, int h, int w, int sx, int sy) {
    int rel = 1;
    int n = h * w;
    for (int i = 0; i < n; ++i) d[i] = 0;
    d[sx * w + sy] = rel;
    return rel;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_distance_seed(int *d, int h, int w, int sx, int sy)
{
    int rel = 1;
    int n = h * w;

    if (n > 0) {
        int32_t *base = (int32_t *)d;
        size_t remaining = (size_t)n;

        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t v0 = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(base, v0, vl);
            base += vl;
            remaining -= vl;
        }
    }

    d[sx * w + sy] = rel;
    return rel;
}
