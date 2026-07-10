/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5736
 * Dataset record id: teacher::codenet_eba5047fd7d8c5ed_variant_a::grounded_direct_v1
 * sample_id: codenet_eba5047fd7d8c5ed_variant_a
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
long long strided_threshold_product(const int *data, int n, int stride, int cutoff, long long *prefix_prod) {
    if (data == 0 || prefix_prod == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long acc = 1;
    int out = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(data + i);

        if (v > 1) {
            if (v > cutoff) {
                acc *= (long long)(v - cutoff + 1);
            } else {
                acc *= (long long)v;
            }
        }

        prefix_prod[out++] = acc;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_threshold_product(const int *data, int n, int stride, int cutoff, long long *prefix_prod)
{
    if (data == 0 || prefix_prod == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long acc = 1;
    int out = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ) {
        int rem = (n - i + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e64m1((size_t)rem);

        vint32mf2_t vdata = __riscv_vlse32_v_i32mf2((const int32_t *)(data + i), byte_stride, vl);

        vbool64_t m_gt1 = __riscv_vmsgt_vx_i32mf2_b64(vdata, 1, vl);
        vbool64_t m_gtcut = __riscv_vmsgt_vx_i32mf2_b64(vdata, cutoff, vl);

        vint32mf2_t vtmp = __riscv_vadd_vx_i32mf2(__riscv_vsub_vx_i32mf2(vdata, cutoff, vl), 1, vl);
        vint32mf2_t vfac32 = __riscv_vmerge_vvm_i32mf2(vdata, vtmp, m_gtcut, vl);
        vfac32 = __riscv_vmerge_vvm_i32mf2(__riscv_vmv_v_x_i32mf2(1, vl), vfac32, m_gt1, vl);

        vint64m1_t vfac = __riscv_vsext_vf2_i64m1(vfac32, vl);

        vint64m1_t vscan = vfac;
        vint64m1_t vone = __riscv_vmv_v_x_i64m1(1, vl);
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vbool64_t m = __riscv_vmsgeu_vx_u64m1_b64(vid, offset, vl);
            vint64m1_t vshift = __riscv_vslideup_vx_i64m1(vone, vscan, offset, vl);
            vint64m1_t vmul = __riscv_vmul_vv_i64m1(vscan, vshift, vl);
            vscan = __riscv_vmerge_vvm_i64m1(vscan, vmul, m, vl);
        }

        vint64m1_t vout = __riscv_vmul_vx_i64m1(vscan, (int64_t)acc, vl);
        __riscv_vse64_v_i64m1((int64_t *)(prefix_prod + out), vout, vl);

        out += (int)vl;
        acc = prefix_prod[out - 1];
        i += stride * (int)vl;
    }

    return acc;
}
