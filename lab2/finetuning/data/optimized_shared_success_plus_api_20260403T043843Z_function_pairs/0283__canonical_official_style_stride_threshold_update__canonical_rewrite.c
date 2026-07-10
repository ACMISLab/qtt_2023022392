/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0283
 * Dataset record id: canonical::official_style_stride_threshold_update
 * sample_id: canonical::official_style_stride_threshold_update
 * split: train
 * source: canonical_rewrite
 * source_origin: rvv-intrinsic-doc inspired strided loop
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
void decay_strided(int *samples, int stride, int n, int delta)
{
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        samples[idx] = samples[idx] > delta ? samples[idx] - delta : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void decay_strided(int *samples, int stride, int n, int delta)
{
    if (stride == 0) {
        for (int i = 0; i < n; ++i) {
            samples[0] = samples[0] > delta ? samples[0] - delta : 0;
        }
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int *base = samples + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t decayed = __riscv_vsub_vx_i32m1(vs, delta, vl);
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t out = __riscv_vmax_vv_i32m1(decayed, zeros, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, out, vl);
        i += (int)vl;
    }
}
