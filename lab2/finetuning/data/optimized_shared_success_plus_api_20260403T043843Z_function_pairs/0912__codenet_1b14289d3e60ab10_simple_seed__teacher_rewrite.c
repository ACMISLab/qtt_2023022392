/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0912
 * Dataset record id: teacher::codenet_1b14289d3e60ab10_simple_seed::grounded_direct_v1
 * sample_id: codenet_1b14289d3e60ab10_simple_seed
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
void init(int *d, int h, int w) {
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            d[i * w + j] = -1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *d, int h, int w)
{
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vlmax);

    for (int i = 0; i < h; i++) {
        int row_off = i * w;
        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - j));
            __riscv_vse32_v_i32m1((int32_t *)(d + row_off + j), vneg1, vl);
            j += (int)vl;
        }
    }
}
