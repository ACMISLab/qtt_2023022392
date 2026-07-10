/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1242
 * Dataset record id: teacher::codenet_2c27edf49d898ada_simple_seed::grounded_direct_v1
 * sample_id: codenet_2c27edf49d898ada_simple_seed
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
void init_df(int h, int w, int *d, int *f) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        d[i] = 1000000009;
        f[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_df(int h, int w, int *d, int *f)
{
    int n = h * w;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t vd = __riscv_vmv_v_x_i32m4((int32_t)1000000009, vl);
        vint32m4_t vf = __riscv_vmv_v_x_i32m4((int32_t)0, vl);
        __riscv_vse32_v_i32m4((int32_t *)(d + i), vd, vl);
        __riscv_vse32_v_i32m4((int32_t *)(f + i), vf, vl);
        i += (int)vl;
    }
}
