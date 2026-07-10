/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3850
 * Dataset record id: teacher::codenet_93815b9a5b933a47_variant_a::grounded_direct_v1
 * sample_id: codenet_93815b9a5b933a47_variant_a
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
int reduce_sorted_gap_score(const int *a, const int *b, int n, int stride, long long *score) {
    if (!a || !b || !score || n <= 0 || stride <= 0) {
        return -1;
    }

    long long acc = 0;
    int violations = 0;
    int run_bonus = 0;

    for (int i = stride; i < n; i += stride) {
        int da = a[i] - a[i - stride];
        int db = b[i] - b[i - stride];

        if (da < 0 || db < 0) {
            violations++;
            run_bonus = 0;
        } else {
            run_bonus += (da == db) ? 2 : 1;
        }

        if (a[i] <= b[i]) {
            acc += (long long)(b[i] - a[i]) * (run_bonus + 1);
        } else {
            acc -= (long long)(a[i] - b[i]) * (violations + 1);
        }
    }

    *score = acc;
    return violations;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_sorted_gap_score(const int *a, const int *b, int n, int stride, long long *score)
{
    if (!a || !b || !score || n <= 0 || stride <= 0) {
        return -1;
    }

    long long acc = 0;
    int violations = 0;
    int run_bonus = 0;

    int total = (n - 1) / stride;
    int k = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl_acc = 0;
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, 1);

    while (k < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - k));

        if (vl_acc == 0) {
            vl_acc = __riscv_vsetvl_e64m2(vl);
            vacc = __riscv_vmv_v_x_i64m2(0, vl_acc);
        }

        const int *a_prev_base = a + (ptrdiff_t)k * (ptrdiff_t)stride;
        const int *a_cur_base = a_prev_base + stride;
        const int *b_prev_base = b + (ptrdiff_t)k * (ptrdiff_t)stride;
        const int *b_cur_base = b_prev_base + stride;

        vint32m1_t va_prev = __riscv_vlse32_v_i32m1(a_prev_base, byte_stride, vl);
        vint32m1_t va_cur = __riscv_vlse32_v_i32m1(a_cur_base, byte_stride, vl);
        vint32m1_t vb_prev = __riscv_vlse32_v_i32m1(b_prev_base, byte_stride, vl);
        vint32m1_t vb_cur = __riscv_vlse32_v_i32m1(b_cur_base, byte_stride, vl);

        vint32m1_t v_da = __riscv_vsub_vv_i32m1(va_cur, va_prev, vl);
        vint32m1_t v_db = __riscv_vsub_vv_i32m1(vb_cur, vb_prev, vl);

        vbool32_t m_da_neg = __riscv_vmslt_vx_i32m1_b32(v_da, 0, vl);
        vbool32_t m_db_neg = __riscv_vmslt_vx_i32m1_b32(v_db, 0, vl);
        vbool32_t m_viol = __riscv_vmor_mm_b32(m_da_neg, m_db_neg, vl);
        vbool32_t m_nonviol = __riscv_vmnot_m_b32(m_viol, vl);

        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_one = __riscv_vmv_v_x_i32m1(1, vl);

        vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(v_da, v_db, vl);
        m_eq = __riscv_vmand_mm_b32(m_eq, m_nonviol, vl);
        vint32m1_t v_eq_i32 = __riscv_vmerge_vvm_i32m1(v_zero, v_one, m_eq, vl);

        vint32m1_t v_inc_nonviol = __riscv_vadd_vv_i32m1(v_one, v_eq_i32, vl);
        vint32m1_t v_inc = __riscv_vmerge_vvm_i32m1(v_zero, v_inc_nonviol, m_nonviol, vl);

        vuint32m1_t v_zero_u32 = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t v_one_u32 = __riscv_vmv_v_x_u32m1(1, vl);

        vuint32m1_t v_head = __riscv_vmerge_vvm_u32m1(v_zero_u32, v_one_u32, m_viol, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vbool32_t m_first = __riscv_vmseq_vx_u32m1_b32(vid, 0u, vl);
        vuint32m1_t v_first = __riscv_vmerge_vvm_u32m1(v_zero_u32, v_one_u32, m_first, vl);
        v_head = __riscv_vor_vv_u32m1(v_head, v_first, vl);

        vbool32_t m_carry = __riscv_vmand_mm_b32(m_first, m_nonviol, vl);
        vint32m1_t v_all_carry = __riscv_vmv_v_x_i32m1(run_bonus, vl);
        vint32m1_t v_carry = __riscv_vmerge_vvm_i32m1(v_zero, v_all_carry, m_carry, vl);
        vint32m1_t v_run = __riscv_vadd_vv_i32m1(v_inc, v_carry, vl);

        vint32m1_t v_run_scan = v_run;
        vuint32m1_t v_flag = v_head;
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t v_run_shift = __riscv_vslideup_vx_i32m1(v_zero, v_run_scan, offset, vl);
            vuint32m1_t v_flag_shift = __riscv_vslideup_vx_u32m1(v_zero_u32, v_flag, offset, vl);

            vbool32_t m_add = __riscv_vmseq_vx_u32m1_b32(v_flag_shift, 0u, vl);
            vint32m1_t v_added = __riscv_vadd_vv_i32m1(v_run_scan, v_run_shift, vl);
            v_run_scan = __riscv_vmerge_vvm_i32m1(v_run_scan, v_added, m_add, vl);
            v_flag = __riscv_vor_vv_u32m1(v_flag, v_flag_shift, vl);
        }

        vint32m1_t v_viol_i32 = __riscv_vmerge_vvm_i32m1(v_zero, v_one, m_viol, vl);
        vint32m1_t v_viol_scan = v_viol_i32;
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t v_vs = __riscv_vslideup_vx_i32m1(v_zero, v_viol_scan, offset, vl);
            v_viol_scan = __riscv_vadd_vv_i32m1(v_viol_scan, v_vs, vl);
        }

        vint32m1_t v_viol_after = __riscv_vadd_vx_i32m1(v_viol_scan, violations, vl);

        vint32m1_t v_w_run = __riscv_vadd_vx_i32m1(v_run_scan, 1, vl);
        vint32m1_t v_w_viol = __riscv_vadd_vx_i32m1(v_viol_after, 1, vl);

        vint32m1_t v_diff_le = __riscv_vsub_vv_i32m1(vb_cur, va_cur, vl);
        vint32m1_t v_diff_gt = __riscv_vsub_vv_i32m1(va_cur, vb_cur, vl);

        vint64m2_t v_prod_le = __riscv_vwmul_vv_i64m2(v_diff_le, v_w_run, vl);
        vint64m2_t v_prod_gt = __riscv_vwmul_vv_i64m2(v_diff_gt, v_w_viol, vl);
        vint64m2_t v_neg_gt = __riscv_vneg_v_i64m2(v_prod_gt, vl);

        vbool32_t m_le = __riscv_vmsle_vv_i32m1_b32(va_cur, vb_cur, vl);
        vint64m2_t v_contrib = __riscv_vmerge_vvm_i64m2(v_neg_gt, v_prod_le, m_le, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, v_contrib, vl);

        size_t vl_tail = __riscv_vsetvl_e32m1(vl);
        vint32m1_t v_last_v = __riscv_vslidedown_vx_i32m1(v_viol_scan, vl_tail - 1, vl_tail);
        int vcount = __riscv_vmv_x_s_i32m1_i32(v_last_v);
        violations += vcount;

        vint32m1_t v_last_rb = __riscv_vslidedown_vx_i32m1(v_run_scan, vl_tail - 1, vl_tail);
        run_bonus = __riscv_vmv_x_s_i32m1_i32(v_last_rb);

        k += (int)vl;
    }

    if (vl_acc != 0) {
        vint64m1_t v_init = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v_init, vl_acc);
        acc = __riscv_vmv_x_s_i64m1_i64(v_sum);
    }

    *score = acc;
    return violations;
}
