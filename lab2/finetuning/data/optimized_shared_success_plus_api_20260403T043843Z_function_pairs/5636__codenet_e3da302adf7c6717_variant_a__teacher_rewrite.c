/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5636
 * Dataset record id: teacher::codenet_e3da302adf7c6717_variant_a::grounded_direct_v1
 * sample_id: codenet_e3da302adf7c6717_variant_a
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
int analyze_strided_quadruples(const int *x, int len, int stride, int target, int *score) {
    if (x == 0 || score == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int exact = 0;
    int total_abs_diff = 0;

    for (int i = 0; i + 3 * stride < len; ++i) {
        const int *p = x + i;
        int sum = p[0] + p[stride] + p[2 * stride] + p[3 * stride];
        int diff = sum - target;
        int adiff = diff < 0 ? -diff : diff;

        total_abs_diff += adiff;
        if (diff == 0) {
            ++exact;
            score[i] += 3;
        } else if (diff < 0) {
            score[i] -= adiff;
        } else {
            score[i] += adiff;
        }
    }

    for (int i = 1; i < len; ++i) {
        if (score[i] < score[i - 1]) {
            score[i] += (score[i - 1] - score[i]) / 2;
        }
    }

    return exact - total_abs_diff / (len + stride);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_strided_quadruples(const int *x, int len, int stride, int target, int *score) {
    if (x == 0 || score == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    int count = len - 3 * stride;
    int exact = 0;
    int total_abs_diff = 0;

    if (count > 0) {
        const int32_t *x32 = (const int32_t *)x;
        int32_t *score32 = (int32_t *)score;

        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc_exact = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc_abs = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t i = 0;
        while (i < (size_t)count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)count - i);

            const int32_t *p0 = x32 + i;
            const int32_t *p1 = p0 + stride;
            const int32_t *p2 = p0 + 2 * stride;
            const int32_t *p3 = p0 + 3 * stride;

            vint32m1_t v0 = __riscv_vle32_v_i32m1(p0, vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(p1, vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1(p2, vl);
            vint32m1_t v3 = __riscv_vle32_v_i32m1(p3, vl);

            vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
            vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
            vint32m1_t sum = __riscv_vadd_vv_i32m1(s01, s23, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(sum, (int32_t)target, vl);

            vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vdiff, 0, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);

            vacc_abs = __riscv_vadd_vv_i32m1(vacc_abs, vabs, vl);

            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vexact_inc = __riscv_vmerge_vvm_i32m1(vzero, vone, m_zero, vl);
            vacc_exact = __riscv_vadd_vv_i32m1(vacc_exact, vexact_inc, vl);

            vint32m1_t vscore = __riscv_vle32_v_i32m1(score32 + i, vl);
            vint32m1_t vscore_new = vscore;

            vint32m1_t vscore_add3 = __riscv_vadd_vx_i32m1(vscore, 3, vl);
            vscore_new = __riscv_vmerge_vvm_i32m1(vscore_new, vscore_add3, m_zero, vl);

            vint32m1_t vscore_sub = __riscv_vsub_vv_i32m1(vscore, vabs, vl);
            vscore_new = __riscv_vmerge_vvm_i32m1(vscore_new, vscore_sub, m_neg, vl);

            vint32m1_t vscore_add = __riscv_vadd_vv_i32m1(vscore, vabs, vl);
            vscore_new = __riscv_vmerge_vvm_i32m1(vscore_new, vscore_add, m_pos, vl);

            __riscv_vse32_v_i32m1(score32 + i, vscore_new, vl);
            i += vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red_abs = __riscv_vredsum_vs_i32m1_i32m1(vacc_abs, vzero_max, vlmax);
        vint32m1_t red_exact = __riscv_vredsum_vs_i32m1_i32m1(vacc_exact, vzero_max, vlmax);

        int32_t abs_out = 0;
        int32_t exact_out = 0;
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&abs_out, red_abs, vl1);
        __riscv_vse32_v_i32m1(&exact_out, red_exact, vl1);
        total_abs_diff = (int)abs_out;
        exact = (int)exact_out;
    }

    for (int i = 1; i < len; ++i) {
        if (score[i] < score[i - 1]) {
            score[i] += (score[i - 1] - score[i]) / 2;
        }
    }

    return exact - total_abs_diff / (len + stride);
}
