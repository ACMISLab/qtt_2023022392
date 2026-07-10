/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0510
 * Dataset record id: teacher::codenet_0f91eb46954ac0ec_variant_a::grounded_direct_v1
 * sample_id: codenet_0f91eb46954ac0ec_variant_a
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
int mirror_stride_penalty(const int *data, int n, int stride, int tolerance, int *mismatch_count) {
    int left;
    int right;
    int penalty = 0;
    int count = 0;

    if (mismatch_count != 0) {
        *mismatch_count = 0;
    }
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (tolerance < 0) {
        tolerance = 0;
    }

    left = 0;
    right = n - 1;
    for (; left < right; ++left, --right) {
        int lv = data[left * stride];
        int rv = data[right * stride];
        int diff = lv - rv;

        if (diff < 0) {
            diff = -diff;
        }

        if (diff > tolerance) {
            penalty += diff - tolerance;
            count += 1;
        } else {
            penalty -= diff;
        }
    }

    if ((n & 1) != 0) {
        int mod_base = tolerance + 1;
        int mid = data[(n / 2) * stride];
        if (mid < 0) {
            mid = -mid;
        }
        penalty += mid % mod_base;
    }

    if (mismatch_count != 0) {
        *mismatch_count = count;
    }
    return penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mirror_stride_penalty(const int *data, int n, int stride, int tolerance, int *mismatch_count)
{
    long long penalty = 0;
    int count = 0;

    if (mismatch_count != 0) {
        *mismatch_count = 0;
    }
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (tolerance < 0) {
        tolerance = 0;
    }

    {
        int pair_count = n / 2;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        ptrdiff_t neg_byte_stride = -byte_stride;
        int i = 0;

        while (i < pair_count) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(pair_count - i));
            __riscv_vsetvl_e32m1(vl);

            const int *leftp = data + (ptrdiff_t)i * (ptrdiff_t)stride;
            const int *rightp = data + (ptrdiff_t)(n - 1 - i) * (ptrdiff_t)stride;
            vint32m1_t vlv = __riscv_vlse32_v_i32m1(leftp, byte_stride, vl);
            vint32m1_t vrv = __riscv_vlse32_v_i32m1(rightp, neg_byte_stride, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vlv, vrv, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vneg = __riscv_vmul_vx_i32m1(vdiff, -1, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vabs, tolerance, vl);
            count += (int)__riscv_vcpop_m_b32(m_gt, vl);

            vint32m1_t vpos = __riscv_vsub_vx_i32m1(vabs, tolerance, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vnegabs = __riscv_vsub_vv_i32m1(vzero, vabs, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vnegabs, vpos, m_gt, vl);

            __riscv_vsetvl_e64m1(vl);
            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t red = __riscv_vwredsum_vs_i32m1_i64m1(vcontrib, z, vl);
            penalty += (long long)__riscv_vmv_x_s_i64m1_i64(red);

            i += (int)vl;
        }
    }

    if ((n & 1) != 0) {
        int mod_base = tolerance + 1;
        int mid = data[(n / 2) * stride];

        if (mid < 0) {
            mid = -mid;
        }

        penalty += (long long)(mid % mod_base);
    }

    if (mismatch_count != 0) {
        *mismatch_count = count;
    }
    return (int)penalty;
}
