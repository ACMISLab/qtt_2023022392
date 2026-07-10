/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7081
 * Dataset record id: teacher::codenet_c49f7a90d6dc5e80_simple_seed::grounded_direct_v1
 * sample_id: codenet_c49f7a90d6dc5e80_simple_seed
 * split: val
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
void fill_matrix_neg1(int w, int h, int *d)
{
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            d[j * h + i] = -1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_matrix_neg1(int w, int h, int *d)
{
    if (w <= 0 || h <= 0) {
        return;
    }

    size_t n = (size_t)w * (size_t)h;
    int32_t *p = (int32_t *)d;

    while (n) {
        size_t vl = __riscv_vsetvl_e32m8(n);
        vint32m8_t v = __riscv_vmv_v_x_i32m8(-1, vl);
        __riscv_vse32_v_i32m8(p, v, vl);
        p += vl;
        n -= vl;
    }
}
