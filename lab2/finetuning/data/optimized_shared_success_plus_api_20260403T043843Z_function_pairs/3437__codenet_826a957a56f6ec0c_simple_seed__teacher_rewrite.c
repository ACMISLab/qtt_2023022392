/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3437
 * Dataset record id: teacher::codenet_826a957a56f6ec0c_simple_seed::grounded_direct_v1
 * sample_id: codenet_826a957a56f6ec0c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int mark_composite_step(int *isprime, int lim, int step) {
    int changed = 0;
    if (lim > 0) isprime[0] = 0;
    if (lim > 1) isprime[1] = 0;
    for (int j = step * step; j < lim; j += step) {
        int old = isprime[j];
        isprime[j] = 0;
        changed += old != 0;
    }
    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_composite_step(int *isprime, int lim, int step)
{
    int changed = 0;
    if (lim > 0) isprime[0] = 0;
    if (lim > 1) isprime[1] = 0;

    int start = step * step;
    if (step > 0 && start < lim) {
        int64_t span = (int64_t)lim - (int64_t)start;
        int64_t step64 = (int64_t)step;
        int count = (int)((span + step64 - 1) / step64);

        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
        int32_t *base0 = (int32_t *)(isprime + start);

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            int32_t *p = base0 + (ptrdiff_t)i * (ptrdiff_t)step;

            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, byte_stride, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vcnt = __riscv_vadd_vx_i32m1_m(m_nz, vzero, 1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vcnt, vl);

            __riscv_vsse32_v_i32m1(p, byte_stride, vzero, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        changed = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return changed;
}
