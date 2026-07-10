/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2672
 * Dataset record id: teacher::codenet_624859f0a2e0176d_variant_a::grounded_direct_v1
 * sample_id: codenet_624859f0a2e0176d_variant_a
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
int masked_stride_monotonic_reduce(const int *data, int n, unsigned int mask, int stride, int out_sum[2]) {
    int left_last = 0;
    int right_last = 0;
    int left_ready = 0;
    int right_ready = 0;
    int left_sum = 0;
    int right_sum = 0;
    int penalty = 0;
    int logical = 0;

    if (data == 0 || out_sum == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; i += stride, ++logical) {
        int v = *(data + i);
        if (((mask >> (logical & 31)) & 1u) != 0u) {
            if (left_ready && v < left_last) {
                penalty += left_last - v;
                v = left_last;
            }
            left_last = v;
            left_ready = 1;
            left_sum += v;
        } else {
            if (right_ready && v < right_last) {
                penalty += right_last - v;
                v = right_last;
            }
            right_last = v;
            right_ready = 1;
            right_sum += v;
        }
    }

    out_sum[0] = left_sum;
    out_sum[1] = right_sum;
    return penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int masked_stride_monotonic_reduce(const int *data, int n, unsigned int mask, int stride, int out_sum[2])
{
    int left_last = 0;
    int right_last = 0;
    int left_ready = 0;
    int right_ready = 0;
    if (data == 0 || out_sum == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
    const int neg_inf = (-2147483647 - 1);

    vint32m1_t vleft_sum_acc = vzero;
    vint32m1_t vright_sum_acc = vzero;
    vint32m1_t vpen_acc = vzero;

    for (int logical_base = 0; logical_base < count; ) {
        const size_t vl_chunk = __riscv_vsetvl_e32m1((size_t)(count - logical_base));
        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)logical_base * (ptrdiff_t)stride);
        const vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl_chunk);

        vuint32m1_t vshift = __riscv_vid_v_u32m1(vl_chunk);
        if (logical_base) {
            vshift = __riscv_vadd_vx_u32m1(vshift, (uint32_t)logical_base, vl_chunk);
        }
        vshift = __riscv_vand_vx_u32m1(vshift, 31u, vl_chunk);

        vuint32m1_t vmask = __riscv_vmv_v_x_u32m1((uint32_t)mask, vl_chunk);
        vuint32m1_t vbits = __riscv_vand_vx_u32m1(__riscv_vsrl_vv_u32m1(vmask, vshift, vl_chunk), 1u, vl_chunk);
        vbool32_t m_left = __riscv_vmsne_vx_u32m1_b32(vbits, 0u, vl_chunk);
        vbool32_t m_right = __riscv_vmnot_m_b32(m_left, vl_chunk);

        const vint32m1_t vleft = __riscv_vcompress_vm_i32m1(vs, m_left, vl_chunk);
        const vint32m1_t vright = __riscv_vcompress_vm_i32m1(vs, m_right, vl_chunk);
        const size_t n_left = __riscv_vcpop_m_b32(m_left, vl_chunk);
        const size_t n_right = vl_chunk - n_left;

        if (n_left) {
            const size_t vl = __riscv_vsetvl_e32m1(n_left);
            const vint32m1_t x0 = vleft;
            const int carry = left_ready ? left_last : neg_inf;
            vint32m1_t y = __riscv_vmax_vx_i32m1(x0, carry, vl);
            const vint32m1_t vneg_inf = __riscv_vmv_v_x_i32m1(neg_inf, vl);
            for (size_t step = 1; step < vl; step <<= 1) {
                const vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vneg_inf, y, step, vl);
                y = __riscv_vmax_vv_i32m1(y, shifted, vl);
            }

            vleft_sum_acc = __riscv_vadd_vv_i32m1(vleft_sum_acc, y, vl);
            vpen_acc = __riscv_vadd_vv_i32m1(vpen_acc, __riscv_vsub_vv_i32m1(y, x0, vl), vl);

            left_last = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(y, vl - 1, vl));
            left_ready = 1;
        }

        if (n_right) {
            const size_t vl = __riscv_vsetvl_e32m1(n_right);
            const vint32m1_t x0 = vright;
            const int carry = right_ready ? right_last : neg_inf;
            vint32m1_t y = __riscv_vmax_vx_i32m1(x0, carry, vl);
            const vint32m1_t vneg_inf = __riscv_vmv_v_x_i32m1(neg_inf, vl);
            for (size_t step = 1; step < vl; step <<= 1) {
                const vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vneg_inf, y, step, vl);
                y = __riscv_vmax_vv_i32m1(y, shifted, vl);
            }

            vright_sum_acc = __riscv_vadd_vv_i32m1(vright_sum_acc, y, vl);
            vpen_acc = __riscv_vadd_vv_i32m1(vpen_acc, __riscv_vsub_vv_i32m1(y, x0, vl), vl);

            right_last = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(y, vl - 1, vl));
            right_ready = 1;
        }

        logical_base += (int)vl_chunk;
    }

    const int left_sum = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vleft_sum_acc, vinit, vlmax));
    const int right_sum = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vright_sum_acc, vinit, vlmax));
    const int penalty = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vpen_acc, vinit, vlmax));

    out_sum[0] = left_sum;
    out_sum[1] = right_sum;
    return penalty;
}
