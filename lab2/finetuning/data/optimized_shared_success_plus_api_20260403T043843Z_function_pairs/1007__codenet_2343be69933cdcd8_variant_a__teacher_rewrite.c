/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1007
 * Dataset record id: teacher::codenet_2343be69933cdcd8_variant_a::grounded_direct_v1
 * sample_id: codenet_2343be69933cdcd8_variant_a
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
int filter_stride_and_reduce(const int *src, int n, int stride, int limit, int *dst, int dst_len, int *reduction) {
    int write = 0;
    int acc = 0;
    if (reduction == 0) {
        return 0;
    }
    *reduction = 0;
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || dst_len <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = *(src + i * stride);
        if (v > limit) {
            if (write < dst_len) {
                dst[write] = v - limit;
                ++write;
            }
            acc += v;
        } else if (v < -limit) {
            acc -= v;
        } else {
            acc += v * v;
        }
    }

    *reduction = acc;
    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_stride_and_reduce(const int *src, int n, int stride, int limit, int *dst, int dst_len, int *reduction)
{
    int write = 0;

    if (reduction == 0) {
        return 0;
    }
    *reduction = 0;
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || dst_len <= 0) {
        return 0;
    }

    int neg_limit = -limit;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);

        vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(v, limit, vl);
        vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(v, neg_limit, vl);
        vbool32_t m_any = __riscv_vmor_mm_b32(m_hi, m_lo, vl);
        vbool32_t m_mid = __riscv_vmnot_m_b32(m_any, vl);

        vacc = __riscv_vadd_vv_i32m1_m(m_hi, vacc, v, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m_lo, vacc, vneg, vl);
        vint32m1_t vsq = __riscv_vmul_vv_i32m1(v, v, vl);
        vacc = __riscv_vadd_vv_i32m1_m(m_mid, vacc, vsq, vl);

        if (write < dst_len) {
            size_t cnt = __riscv_vcpop_m_b32(m_hi, vl);
            if (cnt) {
                size_t to_store = cnt;
                int remaining = dst_len - write;
                if (to_store > (size_t)remaining) {
                    to_store = (size_t)remaining;
                }
                if (to_store) {
                    vint32m1_t vsub = __riscv_vsub_vx_i32m1(v, limit, vl);
                    vint32m1_t packed = __riscv_vcompress_vm_i32m1(vsub, m_hi, vl);
                    size_t vl_store = __riscv_vsetvl_e32m1(to_store);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + write), packed, vl_store);
                    write += (int)to_store;
                }
            }
        }

        i += (int)vl;
    }

    vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t reduced = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vlmax);
    int32_t sum_lane[1];
    __riscv_vse32_v_i32m1(sum_lane, reduced, 1);
    *reduction = (int)sum_lane[0];
    return write;
}
