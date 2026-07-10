/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5145
 * Dataset record id: teacher::codenet_cb2a2abc6d9b4c80_variant_a::grounded_direct_v1
 * sample_id: codenet_cb2a2abc6d9b4c80_variant_a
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
int build_strided_prefix_penalty(const int *values, int length, int stride, int penalty_threshold, int *prefix) {
    if (!values || !prefix || length <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    int out_idx = 0;
    for (int i = 0; i < length; i += stride) {
        int v = values[i];
        if (v < penalty_threshold) {
            total += penalty_threshold - v;
        } else {
            total += v;
        }
        prefix[out_idx] = total;
        out_idx++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_prefix_penalty(const int *values, int length, int stride,
                                 int penalty_threshold, int *prefix)
{
    if (!values || !prefix || length <= 0 || stride <= 0) {
        return 0;
    }

    const int count = ((length - 1) / stride) + 1;
    const long byte_stride = (long)stride * (long)sizeof(int);
    int total = 0;

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const int *base = values + (long)i * (long)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, penalty_threshold, vl);
        vint32m1_t vthr = __riscv_vmv_v_x_i32m1(penalty_threshold, vl);
        vint32m1_t vsub = __riscv_vsub_vv_i32m1(vthr, v, vl);
        vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(v, vsub, m_lt, vl);

        vint32m1_t vsum = vdelta;
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vsum, off, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vshift, vl);
        }

        vint32m1_t vprefix = __riscv_vadd_vx_i32m1(vsum, total, vl);
        __riscv_vse32_v_i32m1(prefix + i, vprefix, vl);

        total = prefix[i + (int)vl - 1];
        i += (int)vl;
    }

    return total;
}
