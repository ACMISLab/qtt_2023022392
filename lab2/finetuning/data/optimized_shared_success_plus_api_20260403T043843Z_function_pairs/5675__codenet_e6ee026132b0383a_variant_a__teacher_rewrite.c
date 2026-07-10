/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5675
 * Dataset record id: teacher::codenet_e6ee026132b0383a_variant_a::grounded_direct_v1
 * sample_id: codenet_e6ee026132b0383a_variant_a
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
long long stride_conditional_fold(const int *arr, int n, int stride, int pivot) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const long long mod = 1000000007LL;
    long long product = 1;
    long long penalty = 0;

    for (int i = 0; i < n; ++i) {
        int v = arr[i * stride];
        if (v >= pivot) {
            long long factor = (long long)(v - pivot) + 1;
            product = (product * (factor % mod)) % mod;
        } else {
            penalty += (long long)(pivot - v) * (i + 1);
        }
    }

    return (product + (penalty % mod)) % mod;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_conditional_fold(const int *arr, int n, int stride, int pivot)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const long long mod = 1000000007LL;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vprod = __riscv_vmv_v_x_i64m2(1, vlmax);
    vint64m2_t vpen = __riscv_vmv_v_x_i64m2(0, vlmax);
    const vuint64m2_t vid64 = __riscv_vid_v_u64m2(vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *base = (const int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vv, pivot, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vv, pivot, vl);

        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vv, pivot, vl);
        vint32m1_t vfac_raw = __riscv_vadd_vx_i32m1(vdelta, 1, vl);
        vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vfac32 = __riscv_vmerge_vvm_i32m1(vone32, vfac_raw, m_ge, vl);
        vint64m2_t vfac64 = __riscv_vsext_vf2_i64m2(vfac32, vl);
        vint64m2_t vfac_mod = __riscv_vrem_vx_i64m2(vfac64, mod, vl);

        vprod = __riscv_vrem_vx_i64m2(__riscv_vmul_vv_i64m2(vprod, vfac_mod, vl), mod, vl);

        vint32m1_t vdiff = __riscv_vrsub_vx_i32m1(vv, pivot, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        vint32m1_t vidx_i = __riscv_vreinterpret_v_u32m1_i32m1(vidx);
        vpen = __riscv_vwmacc_vv_i64m2_m(m_lt, vpen, vdiff, vidx_i, vl);

        i += (int)vl;
    }

    for (size_t off = 1; off < vlmax; off <<= 1) {
        vbool32_t mm = __riscv_vmsltu_vx_u64m2_b32(vid64, (uint64_t)(vlmax - off), vlmax);

        vint64m2_t vshift_prod = __riscv_vslidedown_vx_i64m2(vprod, off, vlmax);
        vint64m2_t vmul_prod = __riscv_vmul_vv_i64m2(vprod, vshift_prod, vlmax);
        vmul_prod = __riscv_vrem_vx_i64m2(vmul_prod, mod, vlmax);
        vprod = __riscv_vmerge_vvm_i64m2(vprod, vmul_prod, mm, vlmax);

        vint64m2_t vshift_pen = __riscv_vslidedown_vx_i64m2(vpen, off, vlmax);
        vint64m2_t vadd_pen = __riscv_vadd_vv_i64m2(vpen, vshift_pen, vlmax);
        vpen = __riscv_vmerge_vvm_i64m2(vpen, vadd_pen, mm, vlmax);
    }

    long long product = __riscv_vmv_x_s_i64m2_i64(vprod);
    long long penalty = __riscv_vmv_x_s_i64m2_i64(vpen);

    return (product + (penalty % mod)) % mod;
}
