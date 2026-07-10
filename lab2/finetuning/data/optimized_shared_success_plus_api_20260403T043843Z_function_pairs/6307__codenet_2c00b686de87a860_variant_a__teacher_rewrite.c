/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6307
 * Dataset record id: teacher::codenet_2c00b686de87a860_variant_a::skeleton_first_v1
 * sample_id: codenet_2c00b686de87a860_variant_a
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
void reverse_stride_clamp_reduce(const int *src, int *dst, int length, int src_stride, int dst_stride, int clamp, long long *positive_sum) {
    long long sum = 0;

    if (src == 0 || dst == 0 || length <= 0 || src_stride <= 0 || dst_stride <= 0) {
        if (positive_sum != 0) {
            *positive_sum = 0;
        }
        return;
    }

    for (int i = 0; i < length; ++i) {
        int v = src[(length - 1 - i) * src_stride];
        int updated;

        if (v > clamp) {
            updated = v - clamp;
        } else if (v < -clamp) {
            updated = v + clamp;
        } else {
            updated = 0;
        }

        dst[i * dst_stride] = updated;
        if (updated > 0) {
            sum += (long long)updated;
        }
    }

    if (positive_sum != 0) {
        *positive_sum = sum;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_stride_clamp_reduce(const int *src, int *dst, int length, int src_stride, int dst_stride, int clamp, long long *positive_sum)
{
    if (src == 0 || dst == 0 || length <= 0 || src_stride <= 0 || dst_stride <= 0) {
        if (positive_sum != 0) {
            *positive_sum = 0;
        }
        return;
    }

    long src_byte_stride = -((long)src_stride * (long)sizeof(int));
    long dst_byte_stride = (long)dst_stride * (long)sizeof(int);
    int neg_clamp = -clamp;

    size_t vl_init = __riscv_vsetvl_e32m1((size_t)length);
    vint64m2_t sumv = __riscv_vmv_v_x_i64m2(0, vl_init);

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        const int *src_base = src + (long)(length - 1 - i) * (long)src_stride;

        vint32m1_t v_in = __riscv_vlse32_v_i32m1(src_base, src_byte_stride, vl);
        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(v_in, clamp, vl);
        vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(v_in, neg_clamp, vl);

        vint32m1_t v_hi = __riscv_vsub_vx_i32m1(v_in, clamp, vl);
        vint32m1_t v_lo = __riscv_vadd_vx_i32m1(v_in, clamp, vl);

        vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_zero, v_hi, m_hi, vl);
        v_out = __riscv_vmerge_vvm_i32m1(v_out, v_lo, m_lo, vl);

        __riscv_vsse32_v_i32m1(dst + (long)i * (long)dst_stride, dst_byte_stride, v_out, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v_out, 0, vl);
        vint32m1_t pos32 = __riscv_vmerge_vvm_i32m1(v_zero, v_out, m_pos, vl);
        vint64m2_t pos64 = __riscv_vsext_vf2_i64m2(pos32, vl);
        sumv = __riscv_vadd_vv_i64m2(sumv, pos64, vl);

        i += (int)vl;
    }

    if (positive_sum != 0) {
        long tmp[vl_init];
        __riscv_vse64_v_i64m2(tmp, sumv, vl_init);
        long long sum = 0;
        for (size_t k = 0; k < vl_init; ++k) {
            sum += (long long)tmp[k];
        }
        *positive_sum = sum;
    }
}
