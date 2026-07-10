/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2272
 * Dataset record id: teacher::codenet_5222b4bb255cae0b_variant_a::grounded_direct_v1
 * sample_id: codenet_5222b4bb255cae0b_variant_a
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
int stabilize_mirrored_stride(int *data, int n, int stride, int cap)
{
    int reduced = 0;
    if (data == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (cap < 0) {
        cap = -cap;
    }

    for (int i = 0; i < n / 2; i += stride) {
        int j = n - 1 - i;
        int *left_ptr = data + i;
        int *right_ptr = data + j;
        int left = *left_ptr;
        int right = *right_ptr;
        int diff = left - right;

        if (diff > cap) {
            int move = (diff - cap + 1) / 2;
            *left_ptr = left - move;
            *right_ptr = right + move;
            reduced += diff - cap;
        } else if (diff < -cap) {
            int move = (-diff - cap + 1) / 2;
            *left_ptr = left + move;
            *right_ptr = right - move;
            reduced += -diff - cap;
        } else {
            *left_ptr = right;
            *right_ptr = left;
            reduced += (diff >= 0) ? diff : -diff;
        }
    }

    for (int k = 0; k < n; k += stride) {
        int v = data[k];
        if (v > cap) {
            reduced += cap;
        } else if (v < -cap) {
            reduced += -cap;
        } else {
            reduced += (v >= 0) ? v : -v;
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stabilize_mirrored_stride(int *data, int n, int stride, int cap)
{
    if (data == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (cap < 0) {
        cap = -cap;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t neg_byte_stride = -byte_stride;

    int half = n / 2;
    int pair_count = (half + stride - 1) / stride;
    int sample_count = (n + stride - 1) / stride;
    int max_count = (pair_count > sample_count) ? pair_count : sample_count;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)max_count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int t = 0; t < pair_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - t));
        int base_i = t * stride;

        vint32m1_t vleft = __riscv_vlse32_v_i32m1(data + base_i, byte_stride, vl);
        vint32m1_t vright = __riscv_vlse32_v_i32m1(data + (n - 1 - base_i), neg_byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vleft, vright, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vnegdiff = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
        vint32m1_t vabsdiff = __riscv_vmerge_vvm_i32m1(vdiff, vnegdiff, m_neg, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdiff, cap, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdiff, -cap, vl);

        vbool32_t m_over = __riscv_vmsgt_vx_i32m1_b32(vabsdiff, cap, vl);
        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vabsdiff, cap, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vabsdiff, vdelta, m_over, vl);
        vint32m1_t vmove = __riscv_vsra_vx_i32m1(__riscv_vadd_vx_i32m1(vdelta, 1, vl), 1, vl);

        vint32m1_t vout_left = vright;
        vint32m1_t vout_right = vleft;
        vint32m1_t vleft_minus = __riscv_vsub_vv_i32m1(vleft, vmove, vl);
        vint32m1_t vleft_plus = __riscv_vadd_vv_i32m1(vleft, vmove, vl);
        vint32m1_t vright_plus = __riscv_vadd_vv_i32m1(vright, vmove, vl);
        vint32m1_t vright_minus = __riscv_vsub_vv_i32m1(vright, vmove, vl);
        vout_left = __riscv_vmerge_vvm_i32m1(vout_left, vleft_minus, m_gt, vl);
        vout_right = __riscv_vmerge_vvm_i32m1(vout_right, vright_plus, m_gt, vl);
        vout_left = __riscv_vmerge_vvm_i32m1(vout_left, vleft_plus, m_lt, vl);
        vout_right = __riscv_vmerge_vvm_i32m1(vout_right, vright_minus, m_lt, vl);

        __riscv_vsse32_v_i32m1(data + base_i, byte_stride, vout_left, vl);
        __riscv_vsse32_v_i32m1(data + (n - 1 - base_i), neg_byte_stride, vout_right, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);

        t += (int)vl;
    }

    for (int t = 0; t < sample_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(sample_count - t));
        int base_k = t * stride;

        vint32m1_t vv = __riscv_vlse32_v_i32m1(data + base_k, byte_stride, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vv, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vv, vneg, m_neg, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, cap, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vv, -cap, vl);

        vint32m1_t vterm = vabs;
        vterm = __riscv_vmerge_vxm_i32m1(vterm, cap, m_gt, vl);
        vterm = __riscv_vmerge_vxm_i32m1(vterm, -cap, m_lt, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vterm, vl);

        t += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
