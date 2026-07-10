/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3354
 * Dataset record id: teacher::codenet_7fbc1395dcbe0071_variant_a::grounded_direct_v1
 * sample_id: codenet_7fbc1395dcbe0071_variant_a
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
long long reduce_strided_gcd_score(const int *x, const int *y, int length, int stride, int threshold) {
    long long score = 0;
    int i = 0;

    if (x == 0 || y == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    while (i < length) {
        long long a = (long long)*(x + i);
        long long b = (long long)*(y + i);

        if (a < 0) {
            a = -a;
        }
        if (b < 0) {
            b = -b;
        }

        while (b != 0) {
            long long r = a % b;
            a = b;
            b = r;
        }

        if (a >= (long long)threshold) {
            score += a * (long long)(i + 1);
        } else {
            score -= a;
        }

        i += stride;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_gcd_score(const int *x, const int *y, int length, int stride, int threshold)
{
    if (x == 0 || y == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int i = 0;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    while (i < length) {
        int remaining = ((length - 1 - i) / stride) + 1;
        size_t avl = (size_t)remaining;
        size_t vl = __riscv_vsetvl_e64m2(avl);

        vint32m1_t vx32 = __riscv_vlse32_v_i32m1((const int32_t *)(x + i), byte_stride, vl);
        vint32m1_t vy32 = __riscv_vlse32_v_i32m1((const int32_t *)(y + i), byte_stride, vl);

        vint64m2_t a = __riscv_vwadd_vx_i64m2(vx32, 0, vl);
        vint64m2_t b = __riscv_vwadd_vx_i64m2(vy32, 0, vl);

        vbool32_t ma = __riscv_vmslt_vx_i64m2_b32(a, 0, vl);
        a = __riscv_vmerge_vvm_i64m2(a, __riscv_vneg_v_i64m2(a, vl), ma, vl);
        vbool32_t mb = __riscv_vmslt_vx_i64m2_b32(b, 0, vl);
        b = __riscv_vmerge_vvm_i64m2(b, __riscv_vneg_v_i64m2(b, vl), mb, vl);

        vbool32_t active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
        while (__riscv_vfirst_m_b32(active, vl) >= 0) {
            vint64m2_t r = __riscv_vrem_vv_i64m2_m(active, a, b, vl);
            a = __riscv_vmerge_vvm_i64m2(a, b, active, vl);
            b = __riscv_vmerge_vvm_i64m2(b, r, active, vl);
            active = __riscv_vmsne_vx_i64m2_b32(b, 0, vl);
        }

        vuint64m2_t vid = __riscv_vid_v_u64m2(vl);
        vuint64m2_t idx = __riscv_vadd_vx_u64m2(__riscv_vmul_vx_u64m2(vid, (uint64_t)stride, vl), (uint64_t)(i + 1), vl);
        vint64m2_t idx_i64 = __riscv_vreinterpret_v_u64m2_i64m2(idx);

        vint64m2_t pos = __riscv_vmul_vv_i64m2(a, idx_i64, vl);
        vint64m2_t neg = __riscv_vneg_v_i64m2(a, vl);

        vint64m2_t term;
        if (threshold <= 0) {
            term = pos;
        } else {
            vbool32_t use_pos = __riscv_vmsge_vx_i64m2_b32(a, (long long)threshold, vl);
            term = __riscv_vmerge_vvm_i64m2(neg, pos, use_pos, vl);
        }

        vacc = __riscv_vadd_vv_i64m2(vacc, term, vl);

        i += (int)vl * stride;
    }

    vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}
