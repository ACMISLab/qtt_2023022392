/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3245
 * Dataset record id: teacher::codenet_7ad77d6e9b6036d3_variant_a::grounded_direct_v1
 * sample_id: codenet_7ad77d6e9b6036d3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
long long gcd_reduce_stride(const long long *arr, int n, int stride) {
    if (arr == 0 || n <= 0 || stride <= 0) return 0;
    int i = 0;
    long long g = 0;
    while (i < n) {
        long long v = *(arr + i * stride);
        if (v < 0) v = -v;
        if (g == 0) {
            g = v;
        } else if (v != 0) {
            long long x = g;
            long long y = v;
            while (y > 0) {
                long long r = x % y;
                x = y;
                y = r;
            }
            g = x;
        }
        i++;
    }
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long gcd_reduce_stride(const long long *arr, int n, int stride)
{
    if (arr == 0 || n <= 0 || stride <= 0) return 0;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(long long);
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vint64m1_t vg = __riscv_vmv_v_x_i64m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        const int64_t *base = (const int64_t *)(arr + (ptrdiff_t)i * stride);
        vint64m1_t vv = __riscv_vlse64_v_i64m1(base, byte_stride, vl);

        vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(vv, 0, vl);
        vint64m1_t vneg = __riscv_vneg_v_i64m1(vv, vl);
        vv = __riscv_vmerge_vvm_i64m1(vv, vneg, mneg, vl);

        vint64m1_t aa = vg;
        vint64m1_t bb = vv;
        while (1) {
            vbool64_t bb_ne0 = __riscv_vmsne_vx_i64m1_b64(bb, 0, vl);
            if (__riscv_vcpop_m_b64(bb_ne0, vl) == 0) break;
            vint64m1_t r = __riscv_vrem_vv_i64m1_m(bb_ne0, aa, bb, vl);
            aa = __riscv_vmerge_vvm_i64m1(aa, bb, bb_ne0, vl);
            bb = __riscv_vmerge_vvm_i64m1(bb, r, bb_ne0, vl);
        }
        vg = aa;

        i += (int)vl;
    }

    size_t vl = vlmax;
    while (vl > 1) {
        size_t half = (vl + 1) >> 1;
        (void)__riscv_vsetvl_e64m1(vl);
        vint64m1_t v2 = __riscv_vslidedown_vx_i64m1(vg, half, vl);
        vl = half;
        (void)__riscv_vsetvl_e64m1(vl);

        vint64m1_t aa = vg;
        vint64m1_t bb = v2;
        while (1) {
            vbool64_t bb_ne0 = __riscv_vmsne_vx_i64m1_b64(bb, 0, vl);
            if (__riscv_vcpop_m_b64(bb_ne0, vl) == 0) break;
            vint64m1_t r = __riscv_vrem_vv_i64m1_m(bb_ne0, aa, bb, vl);
            aa = __riscv_vmerge_vvm_i64m1(aa, bb, bb_ne0, vl);
            bb = __riscv_vmerge_vvm_i64m1(bb, r, bb_ne0, vl);
        }
        vg = aa;
    }

    int64_t out = 0;
    (void)__riscv_vsetvl_e64m1(1);
    __riscv_vse64_v_i64m1(&out, vg, 1);
    return (long long)out;
}
