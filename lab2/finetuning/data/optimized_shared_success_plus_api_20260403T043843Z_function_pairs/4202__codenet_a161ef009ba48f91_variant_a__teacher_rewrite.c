/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4202
 * Dataset record id: teacher::codenet_a161ef009ba48f91_variant_a::grounded_direct_v1
 * sample_id: codenet_a161ef009ba48f91_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int reduce_strided_clipped(const int *data, int n, int stride, int gate, int decay) {
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    int peak = data[0];
    for (int i = 0; i < n; ++i) {
        int x = *(data + i * stride);
        if (x > peak) {
            peak = x;
        }
        if (x >= gate) {
            score += x - gate;
        } else {
            score -= decay + (gate - x);
        }
    }

    return score + peak;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_clipped(const int *data, int n, int stride, int gate, int decay)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int peak = data[0];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;
    vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(peak, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *base = data + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vx, vl);

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vx, gate, vl);
        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vx, gate, vl);
        vint32m1_t vdec = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), decay, mlt, vl);
        vdiff = __riscv_vsub_vv_i32m1(vdiff, vdec, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vdiff, vl);
        i += (int)vl;
    }

    int score = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax));
    peak = __riscv_vmv_x_s_i32m1_i32(
        __riscv_vredmax_vs_i32m1_i32m1(vmaxv, __riscv_vmv_v_x_i32m1(peak, vlmax), vlmax));
    return score + peak;
}
