/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3153
 * Dataset record id: teacher::codenet_77b75b424a45c863_variant_a::grounded_direct_v1
 * sample_id: codenet_77b75b424a45c863_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int conditional_stride_blend(int *dst, const int *src, int count, int stride, int base, int *sum_out)
{
    int updates = 0;
    long long sum = 0;

    if (count <= 0 || stride <= 0) {
        if (sum_out != 0) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < count; ++i) {
        int pos = i * stride;
        int cur = dst[pos];
        int in = src[i];

        if (cur == 0) {
            dst[pos] = base + in;
            updates++;
        } else if (cur < in) {
            long long diff = (long long)in - (long long)cur;
            dst[pos] = cur + (int)(diff / 2);
            updates++;
        } else if (cur > in) {
            long long diff = (long long)cur - (long long)in;
            dst[pos] = cur - (int)(diff / 3);
            updates++;
        }

        sum += dst[pos];
    }

    if (sum_out != 0) {
        if (sum > 2147483647LL) {
            *sum_out = 2147483647;
        } else if (sum < -2147483648LL) {
            *sum_out = -2147483648LL;
        } else {
            *sum_out = (int)sum;
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int conditional_stride_blend(int *dst, const int *src, int count, int stride, int base, int *sum_out)
{
    int updates = 0;

    if (count <= 0 || stride <= 0) {
        if (sum_out != 0) {
            *sum_out = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= count; i += (int)vlmax) {
        size_t vl = vlmax;
        int *dstp = dst + (ptrdiff_t)i * stride;

        vint32m1_t vcur = __riscv_vlse32_v_i32m1(dstp, byte_stride, vl);
        vint32m1_t vin = __riscv_vle32_v_i32m1(src + i, vl);

        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vcur, 0, vl);
        vbool32_t m_nonzero = __riscv_vmsne_vx_i32m1_b32(vcur, 0, vl);
        vbool32_t m_lt_raw = __riscv_vmslt_vv_i32m1_b32(vcur, vin, vl);
        vbool32_t m_gt_raw = __riscv_vmslt_vv_i32m1_b32(vin, vcur, vl);
        vbool32_t m_lt = __riscv_vmand_mm_b32(m_lt_raw, m_nonzero, vl);
        vbool32_t m_gt = __riscv_vmand_mm_b32(m_gt_raw, m_nonzero, vl);

        updates += (int)__riscv_vcpop_m_b32(m_zero, vl);
        updates += (int)__riscv_vcpop_m_b32(m_lt, vl);
        updates += (int)__riscv_vcpop_m_b32(m_gt, vl);

        vint32m1_t vout = vcur;

        vint32m1_t out_zero = __riscv_vadd_vx_i32m1(vin, base, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, out_zero, m_zero, vl);

        vint32m1_t diff_lt = __riscv_vsub_vv_i32m1(vin, vcur, vl);
        vint32m1_t half = __riscv_vdiv_vx_i32m1(diff_lt, 2, vl);
        vint32m1_t out_lt = __riscv_vadd_vv_i32m1(vcur, half, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, out_lt, m_lt, vl);

        vint32m1_t diff_gt = __riscv_vsub_vv_i32m1(vcur, vin, vl);
        vint32m1_t third = __riscv_vdiv_vx_i32m1(diff_gt, 3, vl);
        vint32m1_t out_gt = __riscv_vsub_vv_i32m1(vcur, third, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, out_gt, m_gt, vl);

        __riscv_vsse32_v_i32m1(dstp, byte_stride, vout, vl);

        vint64m2_t vout64 = __riscv_vwadd_vx_i64m2(vout, 0, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vout64, vl);
    }

    vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, z64, vlmax);
    long long sum = __riscv_vmv_x_s_i64m1_i64(red);

    for (; i < count; ++i) {
        ptrdiff_t pos = (ptrdiff_t)i * (ptrdiff_t)stride;
        int cur = dst[pos];
        int in = src[i];

        if (cur == 0) {
            dst[pos] = base + in;
            updates++;
        } else if (cur < in) {
            long long diff = (long long)in - (long long)cur;
            dst[pos] = cur + (int)(diff / 2);
            updates++;
        } else if (cur > in) {
            long long diff = (long long)cur - (long long)in;
            dst[pos] = cur - (int)(diff / 3);
            updates++;
        }

        sum += (long long)dst[pos];
    }

    if (sum_out != 0) {
        if (sum > 2147483647LL) {
            *sum_out = 2147483647;
        } else if (sum < -2147483648LL) {
            *sum_out = -2147483648LL;
        } else {
            *sum_out = (int)sum;
        }
    }

    return updates;
}
