/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1361
 * Dataset record id: teacher::codenet_30f29946d317ea4b_variant_a::grounded_direct_v1
 * sample_id: codenet_30f29946d317ea4b_variant_a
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
long long gcd_reduce_strided(const int *arr, int length, int stride) {
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    long long acc = 0;
    while (idx < length) {
        long long x = (long long)arr[idx * stride];
        if (x < 0) {
            x = -x;
        }

        if (x != 0) {
            if (acc == 0) {
                acc = x;
            } else {
                long long a = acc;
                long long b = x;
                while (b != 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                acc = a;
                if (acc == 1) {
                    break;
                }
            }
        }

        idx++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long gcd_reduce_strided(const int *arr, int length, int stride)
{
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)length);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vl);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    for (int idx = 0; idx < length; idx += (int)vl) {
        unsigned int rem = (unsigned int)(length - idx);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

        const int *base = arr + (ptrdiff_t)idx * (ptrdiff_t)stride;
        vint32m1_t v32_tmp = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vl);
        vint32m1_t v32 = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), v32_tmp, m, vl);
        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(v64, 0, vl);
        vint64m2_t vneg = __riscv_vneg_v_i64m2(v64, vl);
        vint64m2_t vabs_i64 = __riscv_vmerge_vvm_i64m2(v64, vneg, mneg, vl);
        vuint64m2_t vabs = __riscv_vreinterpret_v_i64m2_u64m2(vabs_i64);

        vuint64m2_t a = vacc;
        vuint64m2_t b = vabs;
        vbool32_t active = __riscv_vmsne_vx_u64m2_b32(b, 0, vl);
        while (__riscv_vfirst_m_b32(active, vl) >= 0) {
            vuint64m2_t r = __riscv_vremu_vv_u64m2_m(active, a, b, vl);
            vuint64m2_t a_new = __riscv_vmerge_vvm_u64m2(a, b, active, vl);
            vuint64m2_t b_new = __riscv_vmerge_vvm_u64m2(b, r, active, vl);
            a = a_new;
            b = b_new;
            active = __riscv_vmsne_vx_u64m2_b32(b, 0, vl);
        }
        vacc = a;
    }

    size_t n = vl;
    vuint64m2_t v = vacc;
    while (n > 1) {
        size_t half = n >> 1;
        size_t rem = n - half;

        vuint64m2_t vhi = __riscv_vslidedown_vx_u64m2(v, (long)half, n);

        vuint64m2_t a = v;
        vuint64m2_t b = vhi;
        vbool32_t active = __riscv_vmsne_vx_u64m2_b32(b, 0, half);
        while (__riscv_vfirst_m_b32(active, half) >= 0) {
            vuint64m2_t r = __riscv_vremu_vv_u64m2_m(active, a, b, half);
            vuint64m2_t a_new = __riscv_vmerge_vvm_u64m2(a, b, active, half);
            vuint64m2_t b_new = __riscv_vmerge_vvm_u64m2(b, r, active, half);
            a = a_new;
            b = b_new;
            active = __riscv_vmsne_vx_u64m2_b32(b, 0, half);
        }

        vuint64m2_t vnew = a;
        if (n & 1) {
            vuint64m2_t vtail = __riscv_vslidedown_vx_u64m2(v, (long)(2 * half), n);
            vnew = __riscv_vslideup_vx_u64m2(vnew, vtail, (long)half, rem);
            n = rem;
        } else {
            n = half;
        }
        v = vnew;
    }

    return (long long)__riscv_vmv_x_s_u64m2_u64(v);
}
