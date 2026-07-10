/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1626
 * Dataset record id: teacher::codenet_39ec4b3e66f6476f_variant_a::grounded_direct_v1
 * sample_id: codenet_39ec4b3e66f6476f_variant_a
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
int reduce_two_runs_with_stride(const int *left, int l, const int *right, int r, int stride, int *out_score) {
    if (left == 0 || right == 0 || out_score == 0 || l <= 0 || r <= 0 || stride <= 0) {
        return -1;
    }

    int violations = 0;
    int sum = 0;

    for (int i = 0; i + stride < l; i += stride) {
        int a = left[i];
        int b = left[i + stride];
        if (b < a) {
            violations++;
            sum -= (a - b);
        } else {
            sum += (b - a);
        }
    }

    for (int i = 0; i + stride < r; i += stride) {
        int a = right[i];
        int b = right[i + stride];
        if (b < a) {
            violations++;
            sum -= (a - b);
        } else {
            sum += (b - a);
        }
    }

    int common = (l < r) ? l : r;
    for (int i = 0; i < common; i += stride) {
        int delta = left[i] - right[i];
        if (delta >= 0) {
            sum += delta;
        } else {
            sum += delta / 2;
        }
    }

    *out_score = sum;
    return violations;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_two_runs_with_stride(const int *left, int l, const int *right, int r, int stride, int *out_score)
{
    if (left == 0 || right == 0 || out_score == 0 || l <= 0 || r <= 0 || stride <= 0) {
        return -1;
    }

    const int32_t *left32 = (const int32_t *)left;
    const int32_t *right32 = (const int32_t *)right;
    int violations = 0;
    int sum = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vinit0 = __riscv_vmv_v_x_i32m1(0, 1);

    {
        int n_pairs = (l - 1) / stride;
        size_t n_vec = ((size_t)n_pairs / vlmax) * vlmax;

        vint32m1_t vacc_sum = vzero;
        vint32m1_t vacc_viol = vzero;

        const int32_t *pa = left32;
        const int32_t *pb = left32 + stride;
        for (size_t t = 0; t < n_vec; t += vlmax) {
            vint32m1_t va = __riscv_vlse32_v_i32m1(pa, byte_stride, vlmax);
            vint32m1_t vb = __riscv_vlse32_v_i32m1(pb, byte_stride, vlmax);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vb, va, vlmax);
            vacc_sum = __riscv_vadd_vv_i32m1(vacc_sum, vdiff, vlmax);

            vbool32_t is_lt = __riscv_vmslt_vv_i32m1_b32(vb, va, vlmax);
            vint32m1_t vviol_add = __riscv_vmerge_vxm_i32m1(vzero, 1, is_lt, vlmax);
            vacc_viol = __riscv_vadd_vv_i32m1(vacc_viol, vviol_add, vlmax);

            ptrdiff_t bump = (ptrdiff_t)vlmax * (ptrdiff_t)stride;
            pa += bump;
            pb += bump;
        }

        vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc_sum, vinit0, vlmax);
        vint32m1_t v_viol = __riscv_vredsum_vs_i32m1_i32m1(vacc_viol, vinit0, vlmax);
        sum += __riscv_vmv_x_s_i32m1_i32(v_sum);
        violations += __riscv_vmv_x_s_i32m1_i32(v_viol);

        for (int t = (int)n_vec; t < n_pairs; ++t) {
            int a = left[t * stride];
            int b = left[t * stride + stride];
            if (b < a) {
                violations += 1;
            }
            sum += (b - a);
        }
    }

    {
        int n_pairs = (r - 1) / stride;
        size_t n_vec = ((size_t)n_pairs / vlmax) * vlmax;

        vint32m1_t vacc_sum = vzero;
        vint32m1_t vacc_viol = vzero;

        const int32_t *pa = right32;
        const int32_t *pb = right32 + stride;
        for (size_t t = 0; t < n_vec; t += vlmax) {
            vint32m1_t va = __riscv_vlse32_v_i32m1(pa, byte_stride, vlmax);
            vint32m1_t vb = __riscv_vlse32_v_i32m1(pb, byte_stride, vlmax);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vb, va, vlmax);
            vacc_sum = __riscv_vadd_vv_i32m1(vacc_sum, vdiff, vlmax);

            vbool32_t is_lt = __riscv_vmslt_vv_i32m1_b32(vb, va, vlmax);
            vint32m1_t vviol_add = __riscv_vmerge_vxm_i32m1(vzero, 1, is_lt, vlmax);
            vacc_viol = __riscv_vadd_vv_i32m1(vacc_viol, vviol_add, vlmax);

            ptrdiff_t bump = (ptrdiff_t)vlmax * (ptrdiff_t)stride;
            pa += bump;
            pb += bump;
        }

        vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc_sum, vinit0, vlmax);
        vint32m1_t v_viol = __riscv_vredsum_vs_i32m1_i32m1(vacc_viol, vinit0, vlmax);
        sum += __riscv_vmv_x_s_i32m1_i32(v_sum);
        violations += __riscv_vmv_x_s_i32m1_i32(v_viol);

        for (int t = (int)n_vec; t < n_pairs; ++t) {
            int a = right[t * stride];
            int b = right[t * stride + stride];
            if (b < a) {
                violations += 1;
            }
            sum += (b - a);
        }
    }

    {
        int common = (l < r) ? l : r;
        int n_elems = (common - 1) / stride + 1;
        size_t n_vec = ((size_t)n_elems / vlmax) * vlmax;

        vint32m1_t vacc_sum = vzero;
        const int32_t *pL = left32;
        const int32_t *pR = right32;
        for (size_t t = 0; t < n_vec; t += vlmax) {
            vint32m1_t vL = __riscv_vlse32_v_i32m1(pL, byte_stride, vlmax);
            vint32m1_t vR = __riscv_vlse32_v_i32m1(pR, byte_stride, vlmax);
            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vL, vR, vlmax);

            vbool32_t is_neg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vlmax);
            vint32m1_t neg_mask = __riscv_vmerge_vxm_i32m1(vzero, -1, is_neg, vlmax);

            vint32m1_t half = __riscv_vsra_vx_i32m1(vdelta, 1, vlmax);
            vint32m1_t and1 = __riscv_vand_vx_i32m1(vdelta, 1, vlmax);
            vint32m1_t corr = __riscv_vand_vv_i32m1(and1, neg_mask, vlmax);
            vint32m1_t div2 = __riscv_vadd_vv_i32m1(half, corr, vlmax);

            vint32m1_t diff2 = __riscv_vsub_vv_i32m1(div2, vdelta, vlmax);
            vint32m1_t diff2_masked = __riscv_vand_vv_i32m1(diff2, neg_mask, vlmax);
            vint32m1_t contrib = __riscv_vadd_vv_i32m1(vdelta, diff2_masked, vlmax);

            vacc_sum = __riscv_vadd_vv_i32m1(vacc_sum, contrib, vlmax);

            ptrdiff_t bump = (ptrdiff_t)vlmax * (ptrdiff_t)stride;
            pL += bump;
            pR += bump;
        }

        vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc_sum, vinit0, vlmax);
        sum += __riscv_vmv_x_s_i32m1_i32(v_sum);

        for (int t = (int)n_vec; t < n_elems; ++t) {
            int delta = left[t * stride] - right[t * stride];
            if (delta >= 0) {
                sum += delta;
            } else {
                sum += delta / 2;
            }
        }
    }

    *out_score = sum;
    return violations;
}
