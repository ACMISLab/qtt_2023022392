/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1969
 * Dataset record id: teacher::codenet_473fc1afe9f2bf7e_variant_a::grounded_direct_v1
 * sample_id: codenet_473fc1afe9f2bf7e_variant_a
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
long long selective_stride_reduce(const int *arr, int len, int stride, int limit) {
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    long long acc = 1;
    int i = len - 1;
    while (i >= 0) {
        int v = arr[i * stride];
        if (v > limit) {
            acc *= (long long)(v - limit + 1);
        } else if (v >= 0) {
            acc += (long long)(limit - v);
        } else {
            acc -= (long long)v;
        }
        --i;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long selective_stride_reduce(const int *arr, int len, int stride, int limit)
{
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    long long acc = 1;

    size_t remaining = (size_t)len;
    const ptrdiff_t byte_stride = -(ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int *ptr = arr + (ptrdiff_t)(len - 1) * (ptrdiff_t)stride;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t v = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);
        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, limit, vl);
        vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);

        const vint64m2_t vone = __riscv_vmv_v_x_i64m2(1, vl);
        const vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
        const vint64m2_t vlim = __riscv_vmv_v_x_i64m2((long long)limit, vl);

        vint64m2_t vmul = __riscv_vadd_vx_i64m2(__riscv_vsub_vv_i64m2(v64, vlim, vl), 1, vl);
        vmul = __riscv_vmerge_vvm_i64m2(vone, vmul, m_gt, vl);

        vint64m2_t add_ge0 = __riscv_vsub_vv_i64m2(vlim, v64, vl);
        vint64m2_t add_neg = __riscv_vsub_vv_i64m2(vzero, v64, vl);
        vint64m2_t vadd = __riscv_vmerge_vvm_i64m2(add_neg, add_ge0, m_ge0, vl);
        vadd = __riscv_vmerge_vvm_i64m2(vadd, vzero, m_gt, vl);

        vuint64m2_t idx = __riscv_vid_v_u64m2(vl);
        for (size_t step = 1; step < vl; step <<= 1) {
            vint64m2_t mul_p = __riscv_vslidedown_vx_i64m2(vmul, step, vl);
            vint64m2_t add_p = __riscv_vslidedown_vx_i64m2(vadd, step, vl);

            vint64m2_t mul_c = __riscv_vmul_vv_i64m2(vmul, mul_p, vl);
            vint64m2_t add_c = __riscv_vadd_vv_i64m2(__riscv_vmul_vv_i64m2(vadd, mul_p, vl), add_p, vl);

            const uint64_t mod_mask = (uint64_t)((step << 1) - 1);
            vuint64m2_t idx_and = __riscv_vand_vx_u64m2(idx, mod_mask, vl);
            vbool32_t m_mod = __riscv_vmseq_vx_u64m2_b32(idx_and, 0, vl);
            vbool32_t m_lt = __riscv_vmsltu_vx_u64m2_b32(idx, (uint64_t)(vl - step), vl);
            vbool32_t m = __riscv_vmand_mm_b32(m_mod, m_lt, vl);

            vmul = __riscv_vmerge_vvm_i64m2(vmul, mul_c, m, vl);
            vadd = __riscv_vmerge_vvm_i64m2(vadd, add_c, m, vl);
        }

        int64_t reduce_buf[1];
        __riscv_vse64_v_i64m2(reduce_buf, vmul, (size_t)1);
        const long long mul_chunk = (long long)reduce_buf[0];
        __riscv_vse64_v_i64m2(reduce_buf, vadd, (size_t)1);
        const long long add_chunk = (long long)reduce_buf[0];

        acc = acc * mul_chunk + add_chunk;

        remaining -= vl;
        ptr -= (ptrdiff_t)vl * (ptrdiff_t)stride;
    }

    return acc;
}
