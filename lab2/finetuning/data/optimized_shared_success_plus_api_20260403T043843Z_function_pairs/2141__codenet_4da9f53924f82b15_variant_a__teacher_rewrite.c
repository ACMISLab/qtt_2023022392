/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2141
 * Dataset record id: teacher::codenet_4da9f53924f82b15_variant_a::grounded_direct_v1
 * sample_id: codenet_4da9f53924f82b15_variant_a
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
long long reduce_with_adaptive_stride(const int *src, int n, int *state) {
    if (src == 0 || state == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        state[i] = 0;
    }

    for (int i = 0; i < n; ++i) {
        int base = src[i] >= 0 ? src[i] : -src[i];
        int stride = (base % 7) + 1;

        for (int j = i + stride; j < n; j += stride) {
            if (src[j] >= src[i]) {
                state[j] += 1;
            } else {
                state[j] -= 1;
            }
        }
    }

    long long total = 0;
    for (int i = 0; i < n; ++i) {
        if (state[i] > 1) {
            total += (long long)src[i] * state[i];
        } else if (state[i] < 0) {
            total -= (long long)src[i] * (-state[i]);
        } else {
            total += src[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_with_adaptive_stride(const int *src, int n, int *state)
{
    if (src == 0 || state == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(state + i), vzero, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        int pivot = src[i];
        int base = pivot >= 0 ? pivot : -pivot;
        int stride = (base % 7) + 1;

        int j = i + stride;
        if (j >= n) {
            continue;
        }

        if (stride == 1) {
            for (; j < n;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + j), vl);
                vint32m1_t vstate = __riscv_vle32_v_i32m1((const int32_t *)(state + j), vl);
                vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vsrc, pivot, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
                vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vneg1, vone, mge, vl);
                vstate = __riscv_vadd_vv_i32m1(vstate, vdelta, vl);
                __riscv_vse32_v_i32m1((int32_t *)(state + j), vstate, vl);
                j += (int)vl;
            }
        } else {
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
            for (; j < n;) {
                size_t avail = (size_t)((n - j + stride - 1) / stride);
                size_t vl = __riscv_vsetvl_e32m1(avail);
                vint32m1_t vsrc = __riscv_vlse32_v_i32m1((const int32_t *)(src + j), byte_stride, vl);
                vint32m1_t vstate = __riscv_vlse32_v_i32m1((const int32_t *)(state + j), byte_stride, vl);
                vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vsrc, pivot, vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
                vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vneg1, vone, mge, vl);
                vstate = __riscv_vadd_vv_i32m1(vstate, vdelta, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(state + j), byte_stride, vstate, vl);
                j += (int)(vl * (size_t)stride);
            }
        }
    }

    const size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vsrc32 = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
        vint32m1_t vstate32 = __riscv_vle32_v_i32m1((const int32_t *)(state + i), vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vstate32, 1, vl);
        vbool32_t m_lt0 = __riscv_vmslt_vx_i32m1_b32(vstate32, 0, vl);
        vbool32_t m_mul = __riscv_vmor_mm_b32(m_gt1, m_lt0, vl);

        vint64m2_t vsrc64 = __riscv_vwcvt_x_x_v_i64m2(vsrc32, vl);
        vint64m2_t vstate64 = __riscv_vwcvt_x_x_v_i64m2(vstate32, vl);
        vint64m2_t vmul = __riscv_vmul_vv_i64m2(vsrc64, vstate64, vl);
        vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vsrc64, vmul, m_mul, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vcontrib, vl);

        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
