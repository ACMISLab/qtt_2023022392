/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4082
 * Dataset record id: teacher::codenet_9d2f4212732cc21c_variant_a::grounded_direct_v1
 * sample_id: codenet_9d2f4212732cc21c_variant_a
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
int mirror_stride_reduce(int *a, int len, int stride, int limit) {
    int sum = 0;
    if (len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < len / 2; i += stride) {
        int j = len - 1 - i;
        int delta = a[i] - a[j];

        if (delta > limit) {
            delta = limit;
        } else if (delta < -limit) {
            delta = -limit;
        }

        if (((i / stride) & 1) == 0) {
            a[i] -= delta;
            a[j] += delta;
        } else {
            a[i] += delta;
            a[j] -= delta;
        }

        sum += a[i] + a[j];
    }

    if ((len & 1) != 0) {
        int mid = len / 2;
        if (a[mid] > limit) {
            a[mid] = limit;
        } else if (a[mid] < -limit) {
            a[mid] = -limit;
        }
        sum += a[mid];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mirror_stride_reduce(int *a, int len, int stride, int limit)
{
    if (len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int half = len / 2;
    int count = (half > 0) ? ((half + stride - 1) / stride) : 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const ptrdiff_t neg_byte_stride = -byte_stride;

    int sum = 0;
    int k = 0;

    if (count > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vuint32m1_t vlane = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vlane_parity = __riscv_vand_vx_u32m1(vlane, 1u, vl);
        vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vl);

        for (; k + (int)vl <= count; k += (int)vl) {
            ptrdiff_t base_i = (ptrdiff_t)k * (ptrdiff_t)stride;
            ptrdiff_t base_j = (ptrdiff_t)(len - 1) - base_i;

            const vint32m1_t vai = __riscv_vlse32_v_i32m1((const int32_t *)(a + base_i), byte_stride, vl);
            const vint32m1_t vaj = __riscv_vlse32_v_i32m1((const int32_t *)(a + base_j), neg_byte_stride, vl);

            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vai, vaj, vl);
            const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdelta, limit, vl);
            const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdelta, -limit, vl);
            const vbool32_t m_lt2 = __riscv_vmandn_mm_b32(m_lt, m_gt, vl);
            vdelta = __riscv_vmerge_vxm_i32m1(vdelta, limit, m_gt, vl);
            vdelta = __riscv_vmerge_vxm_i32m1(vdelta, -limit, m_lt2, vl);

            const vint32m1_t ai_minus = __riscv_vsub_vv_i32m1(vai, vdelta, vl);
            const vint32m1_t ai_plus = __riscv_vadd_vv_i32m1(vai, vdelta, vl);
            const vint32m1_t aj_plus = __riscv_vadd_vv_i32m1(vaj, vdelta, vl);
            const vint32m1_t aj_minus = __riscv_vsub_vv_i32m1(vaj, vdelta, vl);

            unsigned k_parity = (unsigned)(k & 1);
            const vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vlane_parity, k_parity, vl);
            const vint32m1_t ai_new = __riscv_vmerge_vvm_i32m1(ai_plus, ai_minus, meven, vl);
            const vint32m1_t aj_new = __riscv_vmerge_vvm_i32m1(aj_minus, aj_plus, meven, vl);

            __riscv_vsse32_v_i32m1((int32_t *)(a + base_i), byte_stride, ai_new, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(a + base_j), neg_byte_stride, aj_new, vl);

            const vint32m1_t vpair = __riscv_vadd_vv_i32m1(ai_new, aj_new, vl);
            const vint64m2_t vpair64 = __riscv_vwadd_vx_i64m2(vpair, 0, vl);
            vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vpair64, vl);
        }

        {
            const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl);
            const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero64, vl);
            int64_t part = 0;
            __riscv_vse64_v_i64m1(&part, vred, 1);
            sum = (int)part;
        }
    }

    for (; k < count; ++k) {
        int i = k * stride;
        int j = len - 1 - i;
        int delta = a[i] - a[j];

        if (delta > limit) {
            delta = limit;
        } else if (delta < -limit) {
            delta = -limit;
        }

        if ((k & 1) == 0) {
            a[i] -= delta;
            a[j] += delta;
        } else {
            a[i] += delta;
            a[j] -= delta;
        }

        sum += a[i] + a[j];
    }

    if ((len & 1) != 0) {
        int mid = len / 2;
        if (a[mid] > limit) {
            a[mid] = limit;
        } else if (a[mid] < -limit) {
            a[mid] = -limit;
        }
        sum += a[mid];
    }

    return sum;
}
