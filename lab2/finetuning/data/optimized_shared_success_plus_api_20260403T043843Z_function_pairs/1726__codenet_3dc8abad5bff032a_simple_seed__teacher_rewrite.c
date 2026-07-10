/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1726
 * Dataset record id: teacher::codenet_3dc8abad5bff032a_simple_seed::grounded_direct_v1
 * sample_id: codenet_3dc8abad5bff032a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
int simple_seed(int h, const int *restrict fall, int res) {
    int fg = 0;
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < 5; ++j) {
            fg |= fall[i * 5 + j];
        }
    }
    if (!fg) return res;
    return res + fg;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int h, const int *restrict fall, int res)
{
    int fg = 0;
    if (h > 0) {
        int n = h * 5;
        const int32_t *base = (const int32_t *)fall;

        size_t i = 0;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (i < (size_t)n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)n - i);
            vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
            vacc = __riscv_vor_vv_i32m1(vacc, v, vl);
            i += vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredor_vs_i32m1_i32m1(vacc, vzero, vlmax);
        fg = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }
    if (!fg) {
        return res;
    }
    return res + fg;
}
