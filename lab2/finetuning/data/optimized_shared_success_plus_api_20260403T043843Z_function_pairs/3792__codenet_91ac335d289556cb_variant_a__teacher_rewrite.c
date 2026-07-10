/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3792
 * Dataset record id: teacher::codenet_91ac335d289556cb_variant_a::grounded_direct_v1
 * sample_id: codenet_91ac335d289556cb_variant_a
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
int stride_conditional_reduce(const int *data, int count, int stride, int gate, int *out_sum)
{
    if (data == 0 || out_sum == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    int sum = 0;
    int nondecreasing = 1;
    int prev = data[0];

    for (int i = 0; i < count; ++i) {
        int v = data[i * stride];

        if (i > 0 && v < prev) {
            nondecreasing = 0;
        }

        if (v >= gate) {
            sum += v;
        } else if (v >= 0) {
            sum += v - gate;
        } else {
            sum += v + gate;
        }

        if ((i & 1) != 0 && v > prev) {
            sum += (v - prev) / 2;
        }

        prev = v;
    }

    *out_sum = sum;
    return nondecreasing;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduce(const int *data, int count, int stride, int gate, int *out_sum)
{
    if (data == 0 || out_sum == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    int sum = 0;
    int nondecreasing = 1;

    {
        int v = data[0];
        if (v >= gate) {
            sum += v;
        } else if (v >= 0) {
            sum += v - gate;
        } else {
            sum += v + gate;
        }
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int i = 1;
    if (i < count) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(count - i));
        vint32m4_t vsum = __riscv_vmv_v_x_i32m4(0, vl);
        vint32m4_t vgate = __riscv_vmv_v_x_i32m4(gate, vl);
        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vuint32m4_t vid_and1 = __riscv_vand_vx_u32m4(vid, 1u, vl);
        vbool8_t m_j_odd = __riscv_vmsne_vx_u32m4_b8(vid_and1, 0u, vl);

        for (; i + (int)vl <= count; i += (int)vl) {
            vint32m4_t vcur = __riscv_vlse32_v_i32m4((const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride),
                                                    byte_stride, vl);
            vint32m4_t vprev = __riscv_vlse32_v_i32m4(
                (const int32_t *)(data + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride), byte_stride, vl);

            vint32m4_t diff = __riscv_vsub_vv_i32m4(vcur, vprev, vl);
            vbool8_t m_decr = __riscv_vmslt_vx_i32m4_b8(diff, 0, vl);
            if (nondecreasing && __riscv_vfirst_m_b8(m_decr, vl) >= 0) {
                nondecreasing = 0;
            }

            vbool8_t m_ge_gate = __riscv_vmsge_vx_i32m4_b8(vcur, gate, vl);
            vbool8_t m_not_ge_gate = __riscv_vmnot_m_b8(m_ge_gate, vl);
            vbool8_t m_ge0 = __riscv_vmsge_vx_i32m4_b8(vcur, 0, vl);
            vbool8_t m_neg = __riscv_vmslt_vx_i32m4_b8(vcur, 0, vl);

            vbool8_t m_sub = __riscv_vmand_mm_b8(m_not_ge_gate, m_ge0, vl);
            vbool8_t m_add = __riscv_vmand_mm_b8(m_not_ge_gate, m_neg, vl);

            vint32m4_t term = vcur;
            term = __riscv_vsub_vv_i32m4_m(m_sub, term, vgate, vl);
            term = __riscv_vadd_vv_i32m4_m(m_add, term, vgate, vl);

            vbool8_t m_odd = (i & 1) ? __riscv_vmnot_m_b8(m_j_odd, vl) : m_j_odd;
            vbool8_t m_gt_prev = __riscv_vmsgt_vx_i32m4_b8(diff, 0, vl);
            vbool8_t m_extra = __riscv_vmand_mm_b8(m_odd, m_gt_prev, vl);

            vint32m4_t half = __riscv_vdiv_vx_i32m4(diff, 2, vl);
            term = __riscv_vadd_vv_i32m4_m(m_extra, term, half, vl);

            vsum = __riscv_vadd_vv_i32m4(vsum, term, vl);
        }

        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vsum, acc, vl);
        int32_t sum_vec;
        __riscv_vse32_v_i32m1(&sum_vec, red, 1);
        sum += (int)sum_vec;

        int prev = data[(ptrdiff_t)(i - 1) * (ptrdiff_t)stride];
        for (; i < count; ++i) {
            int v = data[(ptrdiff_t)i * (ptrdiff_t)stride];

            if (v < prev) {
                nondecreasing = 0;
            }

            if (v >= gate) {
                sum += v;
            } else if (v >= 0) {
                sum += v - gate;
            } else {
                sum += v + gate;
            }

            if ((i & 1) != 0 && v > prev) {
                sum += (v - prev) / 2;
            }

            prev = v;
        }
    }

    *out_sum = sum;
    return nondecreasing;
}
