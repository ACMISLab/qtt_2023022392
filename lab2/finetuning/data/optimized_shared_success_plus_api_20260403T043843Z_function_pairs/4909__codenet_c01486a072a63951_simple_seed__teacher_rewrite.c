/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4909
 * Dataset record id: teacher::codenet_c01486a072a63951_simple_seed::grounded_direct_v1
 * sample_id: codenet_c01486a072a63951_simple_seed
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
void init_distance_grid(int h, int w, int *d, int start_r, int start_c) {
    const int inf = 1000000000;
    for (int i = 1; i <= h; i++) {
        for (int j = 1; j <= w; j++) {
            d[i * (w + 1) + j] = inf;
        }
    }
    d[start_r * (w + 1) + start_c] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_grid(int h, int w, int *d, int start_r, int start_c)
{
    const int32_t inf = 1000000000;
    int32_t *base = (int32_t *)d;
    int stride = w + 1;

    for (int i = 1; i <= h; ++i) {
        int32_t *row = base + i * stride + 1;
        size_t remaining = (size_t)w;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vmv_v_x_i32m1(inf, vl);
            __riscv_vse32_v_i32m1(row, v, vl);
            row += vl;
            remaining -= vl;
        }
    }

    base[start_r * stride + start_c] = 0;
}
