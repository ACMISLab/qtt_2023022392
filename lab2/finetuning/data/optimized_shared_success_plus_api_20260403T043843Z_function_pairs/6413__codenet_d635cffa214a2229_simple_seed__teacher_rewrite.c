/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6413
 * Dataset record id: teacher::codenet_d635cffa214a2229_simple_seed::skeleton_first_v1
 * sample_id: codenet_d635cffa214a2229_simple_seed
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
void change(int h, int W, int *f) {
    for (int j = 0; j < W; j++) {
        f[h * W + j] = !f[h * W + j];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void change(int h, int W, int *f)
{
    if (W <= 0) return;

    int base = h * W;
    int32_t *p = (int32_t *)(f + base);
    size_t remaining = (size_t)W;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
        vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t out = __riscv_vmerge_vxm_i32m1(vzero, 1, mz, vl);
        __riscv_vse32_v_i32m1(p, out, vl);

        p += vl;
        remaining -= vl;
    }
}
