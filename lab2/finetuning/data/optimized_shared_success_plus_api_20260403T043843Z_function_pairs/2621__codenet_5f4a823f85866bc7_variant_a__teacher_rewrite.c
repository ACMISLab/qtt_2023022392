/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2621
 * Dataset record id: teacher::codenet_5f4a823f85866bc7_variant_a::grounded_direct_v1
 * sample_id: codenet_5f4a823f85866bc7_variant_a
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
int stride_conditioned_reduce(const int *src, int *tag, int n, int stride, int threshold)
{
    if (n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; ++i) {
        tag[i] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        int pivot = src[i];
        if (pivot >= threshold) {
            tag[i] = 1;
            for (int j = i + stride; j < n; j += stride) {
                int cur = *(src + j);
                if (cur > pivot) {
                    tag[j] += 2;
                } else if (cur < pivot - threshold) {
                    tag[j] -= 1;
                }
            }
        }
    }

    int acc = 0;
    for (int i = 0; i < n; ++i) {
        if (tag[i] > 0) {
            acc += src[i] * tag[i];
        } else if ((i % stride) == 0) {
            acc -= src[i];
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditioned_reduce(const int *src, int *tag, int n, int stride, int threshold)
{
    if (n <= 0) return 0;
    if (stride <= 0) stride = 1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(tag + i, vz, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        int pivot = src[i];
        if (pivot >= threshold) {
            tag[i] = 1;

            int j_start = i + stride;
            if (j_start < n) {
                int count = (n - j_start + stride - 1) / stride;
                int pivot_minus_threshold = pivot - threshold;
                for (int t = 0; t < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));

                    const int *src_base = src + j_start + t * stride;
                    int *tag_base = tag + j_start + t * stride;

                    vint32m1_t vcur = __riscv_vlse32_v_i32m1(src_base, byte_stride, vl);
                    vint32m1_t vtag = __riscv_vlse32_v_i32m1(tag_base, byte_stride, vl);

                    vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vcur, pivot, vl);
                    vbool32_t m_lt_raw =
                        __riscv_vmslt_vx_i32m1_b32(vcur, pivot_minus_threshold, vl);
                    vbool32_t m_le_pivot = __riscv_vmsle_vx_i32m1_b32(vcur, pivot, vl);
                    vbool32_t m_lt = __riscv_vmand_mm_b32(m_lt_raw, m_le_pivot, vl);

                    vtag = __riscv_vadd_vx_i32m1_m(m_gt, vtag, 2, vl);
                    vtag = __riscv_vadd_vx_i32m1_m(m_lt, vtag, -1, vl);

                    __riscv_vsse32_v_i32m1(tag_base, byte_stride, vtag, vl);
                    t += (int)vl;
                }
            }
        }
    }

    int sum_pos_tail = 0;
    int sum_pos = 0;
    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        int i = 0;
        for (; i + (int)vl <= n; i += (int)vl) {
            vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + i, vl);
            vint32m1_t vtag = __riscv_vle32_v_i32m1(tag + i, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vtag, 0, vl);
            vint32m1_t vprod = __riscv_vmul_vv_i32m1(vsrc, vtag, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m_pos, vacc, vprod, vl);
        }
        for (; i < n; ++i) {
            int tval = tag[i];
            if (tval > 0) {
                sum_pos_tail += src[i] * tval;
            }
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        sum_pos = __riscv_vmv_x_s_i32m1_i32(vred) + sum_pos_tail;
    }

    int sum_sub_tail = 0;
    int sum_sub = 0;
    {
        int count = (n + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        int t = 0;
        for (; t + (int)vl <= count; t += (int)vl) {
            const int *src_base = src + t * stride;
            const int *tag_base = tag + t * stride;
            vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src_base, byte_stride, vl);
            vint32m1_t vtag = __riscv_vlse32_v_i32m1(tag_base, byte_stride, vl);
            vbool32_t m_nonpos = __riscv_vmsle_vx_i32m1_b32(vtag, 0, vl);
            vacc = __riscv_vadd_vv_i32m1_m(m_nonpos, vacc, vsrc, vl);
        }
        for (; t < count; ++t) {
            int idx = t * stride;
            if (tag[idx] <= 0) {
                sum_sub_tail += src[idx];
            }
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        sum_sub = __riscv_vmv_x_s_i32m1_i32(vred) + sum_sub_tail;
    }

    return sum_pos - sum_sub;
}
