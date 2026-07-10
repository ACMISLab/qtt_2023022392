/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2005
 * Dataset record id: teacher::codenet_48ca0c882defa7c8_variant_a::grounded_direct_v1
 * sample_id: codenet_48ca0c882defa7c8_variant_a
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
int merge_strided_with_penalty(const int *left, int left_len, int left_stride,
                               const int *right, int right_len, int right_stride,
                               int *out, int out_stride, int penalty_threshold,
                               long long *penalty_sum)
{
    int i = 0;
    int j = 0;
    int k = 0;
    int has_prev = 0;
    int prev = 0;
    long long acc = 0;

    if (left_len < 0 || right_len < 0 || left_stride <= 0 || right_stride <= 0 || out_stride <= 0) {
        if (penalty_sum) {
            *penalty_sum = 0;
        }
        return 0;
    }

    while (i < left_len && j < right_len) {
        int lv = left[i * left_stride];
        int rv = right[j * right_stride];
        int cur;

        if (lv <= rv) {
            cur = lv;
            i++;
        } else {
            cur = rv;
            j++;
        }

        out[k * out_stride] = cur;

        if (has_prev) {
            int diff = cur - prev;
            if (diff < 0) {
                diff = -diff;
            }

            if (diff >= penalty_threshold) {
                acc += (long long)diff;
            } else {
                acc += (long long)diff * (long long)diff;
            }
        } else {
            has_prev = 1;
        }

        prev = cur;
        k++;
    }

    while (i < left_len) {
        int cur = left[i * left_stride];
        out[k * out_stride] = cur;

        if (has_prev) {
            int diff = cur - prev;
            if (diff < 0) {
                diff = -diff;
            }

            if (diff >= penalty_threshold) {
                acc += (long long)diff;
            } else {
                acc += (long long)diff * (long long)diff;
            }
        } else {
            has_prev = 1;
        }

        prev = cur;
        i++;
        k++;
    }

    while (j < right_len) {
        int cur = right[j * right_stride];
        out[k * out_stride] = cur;

        if (has_prev) {
            int diff = cur - prev;
            if (diff < 0) {
                diff = -diff;
            }

            if (diff >= penalty_threshold) {
                acc += (long long)diff;
            } else {
                acc += (long long)diff * (long long)diff;
            }
        } else {
            has_prev = 1;
        }

        prev = cur;
        j++;
        k++;
    }

    if (penalty_sum) {
        *penalty_sum = acc;
    }

    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int merge_strided_with_penalty(const int *left, int left_len, int left_stride,
                               const int *right, int right_len, int right_stride,
                               int *out, int out_stride, int penalty_threshold,
                               long long *penalty_sum)
{
    int i = 0;
    int j = 0;
    int k = 0;
    long long acc = 0;

    if (left_len < 0 || right_len < 0 || left_stride <= 0 || right_stride <= 0 || out_stride <= 0) {
        if (penalty_sum) {
            *penalty_sum = 0;
        }
        return 0;
    }

    while (i < left_len && j < right_len) {
        int lv = left[(ptrdiff_t)i * (ptrdiff_t)left_stride];
        int rv = right[(ptrdiff_t)j * (ptrdiff_t)right_stride];
        int cur;

        if (lv <= rv) {
            cur = lv;
            i++;
        } else {
            cur = rv;
            j++;
        }

        out[(ptrdiff_t)k * (ptrdiff_t)out_stride] = cur;
        k++;
    }

    while (i < left_len) {
        int cur = left[(ptrdiff_t)i * (ptrdiff_t)left_stride];
        out[(ptrdiff_t)k * (ptrdiff_t)out_stride] = cur;
        i++;
        k++;
    }

    while (j < right_len) {
        int cur = right[(ptrdiff_t)j * (ptrdiff_t)right_stride];
        out[(ptrdiff_t)k * (ptrdiff_t)out_stride] = cur;
        j++;
        k++;
    }

    if (penalty_sum && k > 1) {
        ptrdiff_t out_bstride = (ptrdiff_t)out_stride * (ptrdiff_t)sizeof(int);
        int t = 1;
        size_t total = (size_t)(k - 1);
        size_t vlmax = __riscv_vsetvl_e32m1(total);

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (t < k) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - t));
            const int *prevp = out + (ptrdiff_t)(t - 1) * (ptrdiff_t)out_stride;
            const int *curp = out + (ptrdiff_t)t * (ptrdiff_t)out_stride;

            vint32m1_t vprev = __riscv_vlse32_v_i32m1(prevp, out_bstride, vl);
            vint32m1_t vcur = __riscv_vlse32_v_i32m1(curp, out_bstride, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero32, vdiff, vl);
            vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);

            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vdiff, penalty_threshold, vl);

            vint64m2_t vdiff_w = __riscv_vwadd_vx_i64m2(vdiff, 0, vl);
            vint64m2_t vsq = __riscv_vwmul_vv_i64m2(vdiff, vdiff, vl);
            vint64m2_t vpen = __riscv_vmerge_vvm_i64m2(vsq, vdiff_w, m_ge, vl);

            vacc = __riscv_vadd_vv_i64m2(vacc, vpen, vl);
            t += (int)vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        acc = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    if (penalty_sum) {
        *penalty_sum = acc;
    }

    return k;
}
