/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0307
 * Dataset record id: teacher::codenet_0140ed77c758e5a8_variant_a::grounded_direct_v1
 * sample_id: codenet_0140ed77c758e5a8_variant_a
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
long long accumulate_strided_penalty(const int *samples, int n, int stride, int scale, int limit, int *marks) {
    if (samples == 0 || marks == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    long long total = 0;
    int out_idx = 0;
    for (int i = stride; i < n; i += stride) {
        int current = *(samples + i);
        int previous = *(samples + i - stride);
        int delta = current - previous;

        if (delta > limit) {
            total += (long long)delta * scale;
            marks[out_idx] = 1;
        } else {
            total += (long long)(limit - delta);
            marks[out_idx] = 0;
        }
        out_idx++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_strided_penalty(const int *samples, int n, int stride, int scale, int limit, int *marks)
{
    if (samples == 0 || marks == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    int iterations = (n - 1) / stride;
    if (iterations <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32mf2((size_t)iterations);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    int out_idx = 0;
    for (; out_idx + (int)vlmax <= iterations; out_idx += (int)vlmax) {
        const int *prev_ptr = samples + (ptrdiff_t)out_idx * stride;
        const int *curr_ptr = prev_ptr + stride;
        size_t vl = vlmax;

        vint32mf2_t vprev = __riscv_vlse32_v_i32mf2((const int32_t *)prev_ptr, byte_stride, vl);
        vint32mf2_t vcurr = __riscv_vlse32_v_i32mf2((const int32_t *)curr_ptr, byte_stride, vl);
        vint32mf2_t vdelta = __riscv_vsub_vv_i32mf2(vcurr, vprev, vl);

        vbool64_t m_gt = __riscv_vmsgt_vx_i32mf2_b64(vdelta, limit, vl);

        vint64m1_t vmul = __riscv_vwmul_vx_i64m1(vdelta, scale, vl);
        vint32mf2_t vdiff32 = __riscv_vrsub_vx_i32mf2(vdelta, limit, vl);
        vint64m1_t vdiff = __riscv_vwadd_vx_i64m1(vdiff32, 0, vl);
        vint64m1_t vcontrib = __riscv_vmerge_vvm_i64m1(vdiff, vmul, m_gt, vl);

        vint32mf2_t vmark = __riscv_vmerge_vxm_i32mf2(__riscv_vmv_v_x_i32mf2(0, vl), 1, m_gt, vl);
        __riscv_vse32_v_i32mf2((int32_t *)(marks + out_idx), vmark, vl);

        vacc = __riscv_vadd_vv_i64m1(vacc, vcontrib, vl);
    }

    long long total = 0;
    {
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
        int64_t tmp[1];
        __riscv_vse64_v_i64m1(tmp, vred, 1);
        total += (long long)tmp[0];
    }

    int remaining = iterations - out_idx;
    if (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32mf2((size_t)remaining);
        const int *prev_ptr = samples + (ptrdiff_t)out_idx * stride;
        const int *curr_ptr = prev_ptr + stride;

        vint32mf2_t vprev = __riscv_vlse32_v_i32mf2((const int32_t *)prev_ptr, byte_stride, vl);
        vint32mf2_t vcurr = __riscv_vlse32_v_i32mf2((const int32_t *)curr_ptr, byte_stride, vl);
        vint32mf2_t vdelta = __riscv_vsub_vv_i32mf2(vcurr, vprev, vl);

        vbool64_t m_gt = __riscv_vmsgt_vx_i32mf2_b64(vdelta, limit, vl);

        vint64m1_t vmul = __riscv_vwmul_vx_i64m1(vdelta, scale, vl);
        vint32mf2_t vdiff32 = __riscv_vrsub_vx_i32mf2(vdelta, limit, vl);
        vint64m1_t vdiff = __riscv_vwadd_vx_i64m1(vdiff32, 0, vl);
        vint64m1_t vcontrib = __riscv_vmerge_vvm_i64m1(vdiff, vmul, m_gt, vl);

        vint32mf2_t vmark = __riscv_vmerge_vxm_i32mf2(__riscv_vmv_v_x_i32mf2(0, vl), 1, m_gt, vl);
        __riscv_vse32_v_i32mf2((int32_t *)(marks + out_idx), vmark, vl);

        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vcontrib, __riscv_vmv_v_x_i64m1(0, vl), vl);
        int64_t tmp[1];
        __riscv_vse64_v_i64m1(tmp, vred, 1);
        total += (long long)tmp[0];
    }

    return total;
}
