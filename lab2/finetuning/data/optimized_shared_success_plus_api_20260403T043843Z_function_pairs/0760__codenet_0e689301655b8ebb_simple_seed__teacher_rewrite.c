/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0760
 * Dataset record id: teacher::codenet_0e689301655b8ebb_simple_seed::grounded_direct_v1
 * sample_id: codenet_0e689301655b8ebb_simple_seed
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
void fill_distance_inf(int h, int w, int *d, int inf) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        d[i] = inf;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_distance_inf(int h, int w, int *d, int inf)
{
    int n = h * w;
    if (n <= 0) {
        return;
    }

    size_t remaining = (size_t)n;
    int32_t *p = (int32_t *)d;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8(p, v, vl);
        p += vl;
        remaining -= vl;
    }
}
