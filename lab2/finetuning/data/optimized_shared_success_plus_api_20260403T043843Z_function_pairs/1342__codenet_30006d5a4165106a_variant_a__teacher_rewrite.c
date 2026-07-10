/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1342
 * Dataset record id: teacher::codenet_30006d5a4165106a_variant_a::grounded_direct_v1
 * sample_id: codenet_30006d5a4165106a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int reduce_stride_error(const int *signal, const int *baseline, int *penalty, int length, int stride, int tolerance) {
    int total_penalty = 0;
    if (length <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0, idx = 0; i < length; ++i, idx += stride) {
        int diff = signal[idx] - baseline[idx];
        if (diff < 0) diff = -diff;

        if (diff <= tolerance) {
            penalty[i] -= (tolerance - diff + 1);
        } else {
            penalty[i] += (diff - tolerance);
        }

        total_penalty += penalty[i];
    }

    return total_penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_error(const int *signal, const int *baseline, int *penalty, int length, int stride, int tolerance)
{
    if (length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const ptrdiff_t elem_stride = (ptrdiff_t)stride;
    const ptrdiff_t byte_stride = elem_stride * (ptrdiff_t)sizeof(int);

    const int32_t *sig32 = (const int32_t *)signal;
    const int32_t *base32 = (const int32_t *)baseline;
    int32_t *pen32 = (int32_t *)penalty;

    size_t vl = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    ptrdiff_t idx = 0;
    const int vec_n = (int)vl;
    for (; i + vec_n <= length; i += vec_n, idx += (ptrdiff_t)vec_n * elem_stride) {
        vint32m1_t vs = __riscv_vlse32_v_i32m1(sig32 + idx, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(base32 + idx, byte_stride, vl);
        vint32m1_t vp = __riscv_vle32_v_i32m1(pen32 + i, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vs, vb, vl);
        vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdiff, 31, vl);
        vint32m1_t vx = __riscv_vxor_vv_i32m1(vdiff, vsign, vl);
        vint32m1_t vabs = __riscv_vsub_vv_i32m1(vx, vsign, vl);

        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vabs, tolerance, vl);
        vint32m1_t vbase = __riscv_vsub_vx_i32m1(vdelta, 1, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vabs, tolerance, vl);
        vdelta = __riscv_vadd_vx_i32m1_m(m_gt, vbase, 1, vl);

        vp = __riscv_vadd_vv_i32m1(vp, vdelta, vl);
        __riscv_vse32_v_i32m1(pen32 + i, vp, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vp, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    int32_t total32 = 0;
    __riscv_vse32_v_i32m1(&total32, vres, 1);
    int total_penalty = (int)total32;

    for (; i < length; ++i, idx += elem_stride) {
        int diff = (int)sig32[idx] - (int)base32[idx];
        if (diff < 0) diff = -diff;

        int p = (int)pen32[i];
        int delta = diff - tolerance;
        if (diff <= tolerance) {
            delta -= 1;
        }
        p += delta;
        pen32[i] = (int32_t)p;
        total_penalty += p;
    }

    return total_penalty;
}
