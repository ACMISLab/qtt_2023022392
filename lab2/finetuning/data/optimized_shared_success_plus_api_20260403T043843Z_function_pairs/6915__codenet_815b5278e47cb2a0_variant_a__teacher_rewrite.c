/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6915
 * Dataset record id: teacher::codenet_815b5278e47cb2a0_variant_a::grounded_direct_v1
 * sample_id: codenet_815b5278e47cb2a0_variant_a
 * split: val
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
long long backward_masked_stride_product(const int *data, const unsigned char *mask, int count, int stride, int floor_value) {
    long long acc = 1;
    int i = count - 1;

    if (stride <= 0) {
        return 0;
    }
    if (count <= 0) {
        return 1;
    }

    while (i >= 0) {
        if (mask != 0 && mask[i] == 0) {
            i--;
            continue;
        }

        int v = data[i * stride];
        if (v < floor_value) {
            v = floor_value;
        } else if ((v & 1) == 0) {
            v += 1;
        }

        acc *= (long long)(v + 1);
        i--;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long backward_masked_stride_product(const int *data, const unsigned char *mask, int count, int stride, int floor_value)
{
    long long acc = 1;

    if (stride <= 0) {
        return 0;
    }
    if (count <= 0) {
        return 1;
    }

    if (mask != 0) {
        for (int i = count - 1; i >= 0; --i) {
            if (mask[i] == 0) {
                continue;
            }

            int v = data[(ptrdiff_t)i * (ptrdiff_t)stride];
            if (v < floor_value) {
                v = floor_value;
            } else if ((v & 1) == 0) {
                v += 1;
            }
            acc *= (long long)(v + 1);
        }
        return acc;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t n = (size_t)count;
    const size_t vlmax = __riscv_vsetvl_e32m1(n);

    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint64m2_t vprod = __riscv_vmv_v_x_i64m2(1, vlmax);

    size_t idx = 0;
    while (idx < n) {
        const size_t rem = n - idx;
        const size_t vl = __riscv_vsetvl_e32m1(rem);

        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)idx * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, floor_value, vl);
        vint32m1_t v_clamped = __riscv_vmerge_vxm_i32m1(v, floor_value, m_lt, vl);

        vint32m1_t v_lsb = __riscv_vand_vx_i32m1(v_clamped, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(v_lsb, 0, vl);
        vint32m1_t v_inc = __riscv_vadd_vx_i32m1(v_clamped, 1, vl);
        vint32m1_t v_even_fixed = __riscv_vmerge_vvm_i32m1(v_clamped, v_inc, m_even, vl);

        vbool32_t m_no_clamp = __riscv_vmseq_vv_i32m1_b32(v_clamped, v, vl);
        vint32m1_t v_final = __riscv_vmerge_vvm_i32m1(v_clamped, v_even_fixed, m_no_clamp, vl);

        vint32m1_t v_term = __riscv_vadd_vx_i32m1(v_final, 1, vl);

        if (vl != vlmax) {
            const vbool32_t m_inactive = __riscv_vmsgeu_vx_u32m1_b32(vid, (unsigned)vl, vlmax);
            v_term = __riscv_vmerge_vxm_i32m1(v_term, 1, m_inactive, vlmax);
        }

        const vint64m2_t v_term64 = __riscv_vwadd_vx_i64m2(v_term, 0, vlmax);
        vprod = __riscv_vmul_vv_i64m2(vprod, v_term64, vlmax);

        idx += vl;
    }

    size_t vlr = vlmax;
    vint64m2_t vred = vprod;
    while (vlr > 1) {
        const size_t offset = (vlr + 1) >> 1;
        const size_t vl_mul = vlr - offset;

        vint64m2_t vshift = __riscv_vslidedown_vx_i64m2(vred, offset, vlr);
        const vuint64m2_t rid = __riscv_vid_v_u64m2(vlr);
        const vbool32_t m_one = __riscv_vmsgeu_vx_u64m2_b32(rid, (unsigned long long)vl_mul, vlr);
        vshift = __riscv_vmerge_vxm_i64m2(vshift, 1, m_one, vlr);

        vred = __riscv_vmul_vv_i64m2(vred, vshift, vlr);
        vlr = offset;
    }

    long tmp = 1;
    __riscv_vse64_v_i64m2(&tmp, vred, 1);
    acc = (long long)tmp;
    return acc;
}
