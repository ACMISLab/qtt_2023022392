/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1611
 * Dataset record id: teacher::codenet_39741c50ededd74c_variant_a::grounded_direct_v1
 * sample_id: codenet_39741c50ededd74c_variant_a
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
int accumulate_windowed_stride(const int *arr, int *acc_buf, int n, int c, int b, int stride, int gate)
{
    if (!arr || !acc_buf || n <= 0 || stride <= 0) {
        return 0;
    }

    if (c < 0) {
        c = 0;
    }
    if (b > n) {
        b = n;
    }

    int total = 0;
    for (int i = c; i < b; ++i) {
        int j = i + stride;
        while (j >= n) {
            j -= n;
        }

        int diff = arr[j] - arr[i];
        if (diff > gate) {
            acc_buf[i] += diff;
        } else {
            acc_buf[i] -= diff;
        }
        total += acc_buf[i];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_windowed_stride(const int *arr, int *acc_buf, int n, int c, int b, int stride, int gate)
{
    if (!arr || !acc_buf || n <= 0 || stride <= 0) {
        return 0;
    }

    if (c < 0) {
        c = 0;
    }
    if (b > n) {
        b = n;
    }
    if (c >= b) {
        return 0;
    }

    const int s = stride % n;
    const int wrap_point = n - s;

    int end1 = b;
    if (s != 0 && end1 > wrap_point) {
        end1 = wrap_point;
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)(b - c));
    const int step = (int)vl;

    vint32m1_t v_total = __riscv_vmv_v_x_i32m1(0, vl);
    int total_tail = 0;

    int i = c;
    for (; i + step <= end1; i += step) {
        vint32m1_t va = __riscv_vle32_v_i32m1(arr + i, vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1(arr + i + s, vl);
        vint32m1_t vacc = __riscv_vle32_v_i32m1(acc_buf + i, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vb, va, vl);
        vint32m1_t vacc_plus = __riscv_vadd_vv_i32m1(vacc, vdiff, vl);
        vint32m1_t vacc_minus = __riscv_vsub_vv_i32m1(vacc, vdiff, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdiff, gate, vl);
        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vacc_minus, vacc_plus, m_gt, vl);

        __riscv_vse32_v_i32m1(acc_buf + i, vnew, vl);
        v_total = __riscv_vadd_vv_i32m1(v_total, vnew, vl);
    }
    for (; i < end1; ++i) {
        int j = i + s;
        int diff = arr[j] - arr[i];
        if (diff > gate) {
            acc_buf[i] += diff;
        } else {
            acc_buf[i] -= diff;
        }
        total_tail += acc_buf[i];
    }

    int start2 = c;
    if (start2 < wrap_point) {
        start2 = wrap_point;
    }

    i = start2;
    for (; i + step <= b; i += step) {
        vint32m1_t va = __riscv_vle32_v_i32m1(arr + i, vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1(arr + i - wrap_point, vl);
        vint32m1_t vacc = __riscv_vle32_v_i32m1(acc_buf + i, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vb, va, vl);
        vint32m1_t vacc_plus = __riscv_vadd_vv_i32m1(vacc, vdiff, vl);
        vint32m1_t vacc_minus = __riscv_vsub_vv_i32m1(vacc, vdiff, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdiff, gate, vl);
        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vacc_minus, vacc_plus, m_gt, vl);

        __riscv_vse32_v_i32m1(acc_buf + i, vnew, vl);
        v_total = __riscv_vadd_vv_i32m1(v_total, vnew, vl);
    }
    for (; i < b; ++i) {
        int j = i - wrap_point;
        int diff = arr[j] - arr[i];
        if (diff > gate) {
            acc_buf[i] += diff;
        } else {
            acc_buf[i] -= diff;
        }
        total_tail += acc_buf[i];
    }

    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(v_total, v_zero, vl);
    return __riscv_vmv_x_s_i32m1_i32(v_red) + total_tail;
}
