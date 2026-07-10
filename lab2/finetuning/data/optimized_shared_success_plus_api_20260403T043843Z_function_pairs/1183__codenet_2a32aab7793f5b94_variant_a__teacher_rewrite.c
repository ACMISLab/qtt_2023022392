/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1183
 * Dataset record id: teacher::codenet_2a32aab7793f5b94_variant_a::grounded_direct_v1
 * sample_id: codenet_2a32aab7793f5b94_variant_a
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
unsigned long long reduce_strided_edges(const int *data, int n, int step, int gate) {
    unsigned long long acc = 0;
    if (data == 0 || n <= 2 || step <= 0 || step >= n) {
        return 0;
    }

    for (int i = step; i + step < n; i += step) {
        const int *p = data + i;
        long long center = (long long)p[0];
        long long left = (long long)p[-step];
        long long right = (long long)p[step];
        long long diff = right - left;
        if (diff < 0) {
            diff = -diff;
        }

        if (center >= gate) {
            acc += (unsigned long long)diff * (unsigned long long)step;
        } else {
            long long v = center;
            if (v < 0) {
                v = -v;
            }
            acc += (unsigned long long)v;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reduce_strided_edges(const int *data, int n, int step, int gate)
{
    if (data == 0 || n <= 2 || step <= 0 || step >= n) {
        return 0;
    }

    int count = (n - 1) / step - 1;
    if (count <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
    int64_t gate64 = (int64_t)gate;
    int64_t step64 = (int64_t)step;

    int idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int32_t *center_base = (const int32_t *)(data + (ptrdiff_t)(idx + 1) * (ptrdiff_t)step);

        vint32m1_t vleft32 = __riscv_vlse32_v_i32m1(center_base - step, byte_stride, vl);
        vint32m1_t vcenter32 = __riscv_vlse32_v_i32m1(center_base, byte_stride, vl);
        vint32m1_t vright32 = __riscv_vlse32_v_i32m1(center_base + step, byte_stride, vl);

        vint64m2_t vleft = __riscv_vsext_vf2_i64m2(vleft32, vl);
        vint64m2_t vcenter = __riscv_vsext_vf2_i64m2(vcenter32, vl);
        vint64m2_t vright = __riscv_vsext_vf2_i64m2(vright32, vl);

        vint64m2_t vdiff = __riscv_vsub_vv_i64m2(vright, vleft, vl);
        vbool32_t vdiff_neg = __riscv_vmslt_vx_i64m2_b32(vdiff, 0, vl);
        vint64m2_t vdiff_negated = __riscv_vneg_v_i64m2(vdiff, vl);
        vint64m2_t vabs_diff = __riscv_vmerge_vvm_i64m2(vdiff, vdiff_negated, vdiff_neg, vl);

        vbool32_t vcenter_neg = __riscv_vmslt_vx_i64m2_b32(vcenter, 0, vl);
        vint64m2_t vcenter_negated = __riscv_vneg_v_i64m2(vcenter, vl);
        vint64m2_t vabs_center = __riscv_vmerge_vvm_i64m2(vcenter, vcenter_negated, vcenter_neg, vl);

        vint64m2_t vscaled = __riscv_vmul_vx_i64m2(vabs_diff, step64, vl);
        vbool32_t vuse_scaled = __riscv_vmsge_vx_i32m1_b32(vcenter32, gate, vl);
        vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vabs_center, vscaled, vuse_scaled, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vl);
        idx += (int)vl;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    int64_t acc = __riscv_vmv_x_s_i64m1_i64(vsum);
    return (unsigned long long)acc;
}
