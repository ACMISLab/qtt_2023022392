/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5103
 * Dataset record id: teacher::codenet_c844d8cbf65db2ca_variant_a::grounded_direct_v1
 * sample_id: codenet_c844d8cbf65db2ca_variant_a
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
int rebalance_stride_pairs(int *arr, int n, int stride, int passes, long long *reduced_sum) {
    if (reduced_sum) {
        *reduced_sum = 0;
    }
    if (!arr || n <= 0) {
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }
    if (passes < 1) {
        passes = 1;
    }

    int updates = 0;

    for (int pass = 0; pass < passes; ++pass) {
        int start = (pass & 1) ? stride : 0;
        for (int i = start; i + stride < n; i += 2 * stride) {
            int *left = arr + i;
            int *right = left + stride;
            int lv = *left;
            int rv = *right;

            if (lv > rv) {
                int delta = (lv - rv) / 3;
                if (delta == 0) {
                    delta = 1;
                }
                *left = lv - delta;
                *right = rv + delta;
                ++updates;
            }
        }
    }

    long long acc = 0;
    for (int i = 0; i < n; i += stride) {
        int v = arr[i];
        if (((i / stride) & 1) == 0 || v > 0) {
            acc += v;
        }
    }

    if (reduced_sum) {
        *reduced_sum = acc;
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_stride_pairs(int *arr, int n, int stride, int passes, long long *reduced_sum)
{
    if (reduced_sum) {
        *reduced_sum = 0;
    }
    if (!arr || n <= 0) {
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }
    if (passes < 1) {
        passes = 1;
    }

    int updates = 0;
    int step = stride * 2;
    ptrdiff_t byte_step = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    for (int pass = 0; pass < passes; ++pass) {
        int start = (pass & 1) ? stride : 0;
        int limit = n - stride;
        if (start >= limit) {
            continue;
        }

        int pair_count = (limit - start + step - 1) / step;
        int done_pairs = 0;

        while (done_pairs < pair_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - done_pairs));
            int *base_left = arr + start + done_pairs * step;

            vint32m1_t vleft = __riscv_vlse32_v_i32m1(base_left, byte_step, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(base_left + stride, byte_step, vl);

            vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vleft, vright, vl);
            size_t n_upd = __riscv_vcpop_m_b32(m_gt, vl);
            if (n_upd) {
                vint32m1_t diff = __riscv_vsub_vv_i32m1(vleft, vright, vl);
                vint32m1_t delta = __riscv_vdiv_vx_i32m1(diff, 3, vl);
                vbool32_t m_d0 = __riscv_vmseq_vx_i32m1_b32(delta, 0, vl);
                delta = __riscv_vmerge_vxm_i32m1(delta, 1, m_d0, vl);

                vint32m1_t vleft_out = __riscv_vsub_vv_i32m1(vleft, delta, vl);
                vint32m1_t vright_out = __riscv_vadd_vv_i32m1(vright, delta, vl);
                __riscv_vsse32_v_i32m1_m(m_gt, base_left, byte_step, vleft_out, vl);
                __riscv_vsse32_v_i32m1_m(m_gt, base_left + stride, byte_step, vright_out, vl);
                updates += (int)n_upd;
            }

            done_pairs += (int)vl;
        }
    }

    long long acc = 0;
    size_t term_count = ((size_t)n + (size_t)stride - 1) / (size_t)stride;
    if (term_count) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1(term_count);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        size_t done_terms = 0;
        while (done_terms < term_count) {
            size_t vl = __riscv_vsetvl_e32m1(term_count - done_terms);
            const int *base = arr + (ptrdiff_t)done_terms * (ptrdiff_t)stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)done_terms, vl);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vk, 1u, vl);
            vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            vbool32_t m_inc = __riscv_vmor_mm_b32(m_even, m_pos, vl);

            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
            vacc = __riscv_vadd_vv_i64m2_m(m_inc, vacc, v64, vl);
            done_terms += vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        acc = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    if (reduced_sum) {
        *reduced_sum = acc;
    }

    return updates;
}
