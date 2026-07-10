/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5347
 * Dataset record id: teacher::codenet_d47ef0e223dc0084_simple_seed::grounded_direct_v1
 * sample_id: codenet_d47ef0e223dc0084_simple_seed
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
void initialize_grid(int h, int w, int *d, int inf) {
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            d[i * w + j] = inf;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void initialize_grid(int h, int w, int *d, int inf)
{
    if (h <= 0 || w <= 0) return;

    size_t n = (size_t)h * (size_t)w;
    size_t idx = 0;
    int32_t *base = (int32_t *)(void *)d;
    int32_t v_inf = (int32_t)inf;

    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - idx);
        vint32m8_t v = __riscv_vmv_v_x_i32m8(v_inf, vl);
        __riscv_vse32_v_i32m8(base + idx, v, vl);
        idx += vl;
    }
}
