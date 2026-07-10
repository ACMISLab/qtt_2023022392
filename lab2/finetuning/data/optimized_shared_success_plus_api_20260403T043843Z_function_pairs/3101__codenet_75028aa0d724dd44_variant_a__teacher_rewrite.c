/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3101
 * Dataset record id: teacher::codenet_75028aa0d724dd44_variant_a::grounded_direct_v1
 * sample_id: codenet_75028aa0d724dd44_variant_a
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
long long reduce_strided_product(const int *arr, int n, int stride, int clamp) {
    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (clamp < 1) clamp = 1;

    long long product = 1;
    long long penalty = 0;
    int used = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(arr + i);
        if (v > 0) {
            int factor = v < clamp ? v : clamp;
            product *= (long long)factor;
            used++;
        } else {
            penalty += (long long)(-v);
        }
    }

    if (used == 0) return -penalty;
    return product - penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_product(const int *arr, int n, int stride, int clamp)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (clamp < 1) {
        clamp = 1;
    }

    long long product = 1;
    long long penalty = 0;
    long long used = 0;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax32 = __riscv_vsetvl_e32m1((size_t)-1);

    vint64m2_t vprod = __riscv_vmv_v_x_i64m2(1, vlmax32);
    vint64m2_t vpen = __riscv_vmv_v_x_i64m2(0, vlmax32);
    vint64m2_t vused = __riscv_vmv_v_x_i64m2(0, vlmax32);

    const vuint64m2_t vid = __riscv_vid_v_u64m2(vlmax32);

    int t = 0;
    const int m = (n - 1) / stride + 1;

    for (; t + (int)vlmax32 <= m; t += (int)vlmax32) {
        const int *base = arr + (ptrdiff_t)t * (ptrdiff_t)stride;
        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vlmax32);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vx, 0, vlmax32);
        vbool32_t mnonpos = __riscv_vmsle_vx_i32m1_b32(vx, 0, vlmax32);

        vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vlmax32);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax32);

        vint32m1_t vclamp32 = __riscv_vmin_vx_i32m1(vx, clamp, vlmax32);
        vint32m1_t vfactors32 = __riscv_vmerge_vvm_i32m1(vone32, vclamp32, mpos, vlmax32);

        vint32m1_t vneg32 = __riscv_vneg_v_i32m1(vx, vlmax32);
        vint32m1_t vpen32 = __riscv_vmerge_vvm_i32m1(vzero32, vneg32, mnonpos, vlmax32);

        vint32m1_t vused32 = __riscv_vmerge_vvm_i32m1(vzero32, vone32, mpos, vlmax32);

        vint64m2_t vfactors64 = __riscv_vsext_vf2_i64m2(vfactors32, vlmax32);
        vint64m2_t vpen64 = __riscv_vsext_vf2_i64m2(vpen32, vlmax32);
        vint64m2_t vused64 = __riscv_vsext_vf2_i64m2(vused32, vlmax32);

        vprod = __riscv_vmul_vv_i64m2(vprod, vfactors64, vlmax32);
        vpen = __riscv_vadd_vv_i64m2(vpen, vpen64, vlmax32);
        vused = __riscv_vadd_vv_i64m2(vused, vused64, vlmax32);
    }

    if (t > 0) {
        for (size_t off = 1; off < vlmax32; off <<= 1) {
            vbool32_t mm = __riscv_vmsltu_vx_u64m2_b32(vid, (uint64_t)(vlmax32 - off), vlmax32);

            vint64m2_t vshift_prod = __riscv_vslidedown_vx_i64m2(vprod, off, vlmax32);
            vint64m2_t vmul_prod = __riscv_vmul_vv_i64m2(vprod, vshift_prod, vlmax32);
            vprod = __riscv_vmerge_vvm_i64m2(vprod, vmul_prod, mm, vlmax32);

            vint64m2_t vshift_pen = __riscv_vslidedown_vx_i64m2(vpen, off, vlmax32);
            vint64m2_t vadd_pen = __riscv_vadd_vv_i64m2(vpen, vshift_pen, vlmax32);
            vpen = __riscv_vmerge_vvm_i64m2(vpen, vadd_pen, mm, vlmax32);

            vint64m2_t vshift_used = __riscv_vslidedown_vx_i64m2(vused, off, vlmax32);
            vint64m2_t vadd_used = __riscv_vadd_vv_i64m2(vused, vshift_used, vlmax32);
            vused = __riscv_vmerge_vvm_i64m2(vused, vadd_used, mm, vlmax32);
        }

        product = (long long)__riscv_vmv_x_s_i64m2_i64(vprod);
        penalty = (long long)__riscv_vmv_x_s_i64m2_i64(vpen);
        used = (long long)__riscv_vmv_x_s_i64m2_i64(vused);
    }

    for (int i = t * stride; i < n; i += stride) {
        int v = arr[i];
        if (v > 0) {
            int factor = v < clamp ? v : clamp;
            product *= (long long)factor;
            used++;
        } else {
            penalty += (long long)(-v);
        }
    }

    if (used == 0) {
        return -penalty;
    }
    return product - penalty;
}
