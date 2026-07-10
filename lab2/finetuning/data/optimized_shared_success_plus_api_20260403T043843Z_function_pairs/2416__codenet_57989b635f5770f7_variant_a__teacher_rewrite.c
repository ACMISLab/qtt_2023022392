/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2416
 * Dataset record id: teacher::codenet_57989b635f5770f7_variant_a::grounded_direct_v1
 * sample_id: codenet_57989b635f5770f7_variant_a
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
int check_and_reduce_strided_pair(const int *b, const int *c, int n, int stride, int *reduction)
{
    if (b == 0 || c == 0 || reduction == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int ok = 1;
    int acc = 0;
    int prev_b = b[0];
    int prev_c = c[0];

    for (int i = 0; i < n; i += stride) {
        int cur_b = *(b + i);
        int cur_c = *(c + i);

        if (i >= stride) {
            if (cur_b < prev_b || cur_c < prev_c) {
                ok = 0;
            }
        }

        if (cur_b > cur_c) {
            acc += cur_b - cur_c;
        } else {
            acc += (cur_b + cur_c) / 2;
        }

        prev_b = cur_b;
        prev_c = cur_c;
    }

    *reduction = acc;
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_and_reduce_strided_pair(const int *b, const int *c, int n, int stride, int *reduction)
{
    if (b == 0 || c == 0 || reduction == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int ok = 1;
    int prev_b = b[0];
    int prev_c = c[0];
    const int count = 1 + (n - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    int j = 0;
    for (; j + (int)vl <= count; j += (int)vl) {
        vint32m1_t vb = __riscv_vlse32_v_i32m1(b + (ptrdiff_t)j * stride, byte_stride, vl);
        vint32m1_t vc = __riscv_vlse32_v_i32m1(c + (ptrdiff_t)j * stride, byte_stride, vl);

        vint32m1_t vb_prev = __riscv_vslide1up_vx_i32m1(vb, prev_b, vl);
        vint32m1_t vc_prev = __riscv_vslide1up_vx_i32m1(vc, prev_c, vl);
        vbool32_t mb_ok = __riscv_vmsge_vv_i32m1_b32(vb, vb_prev, vl);
        vbool32_t mc_ok = __riscv_vmsge_vv_i32m1_b32(vc, vc_prev, vl);
        vbool32_t m_ok = __riscv_vmand_mm_b32(mb_ok, mc_ok, vl);
        if (__riscv_vcpop_m_b32(__riscv_vmnot_m_b32(m_ok, vl), vl) != 0) {
            ok = 0;
        }

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vb, vc, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vb, vc, vl);
        vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(vsum, 2, vl);
        vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vb, vc, vl);
        vint32m1_t vterm = __riscv_vmerge_vvm_i32m1(vhalf, vdiff, m_gt, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vterm, vl);

        prev_b = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vb, vl - 1, vl));
        prev_c = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vc, vl - 1, vl));
    }

    int acc = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vl));
    for (; j < count; ++j) {
        const int cur_b = *(b + (ptrdiff_t)j * stride);
        const int cur_c = *(c + (ptrdiff_t)j * stride);
        if (cur_b < prev_b || cur_c < prev_c) {
            ok = 0;
        }
        if (cur_b > cur_c) {
            acc += cur_b - cur_c;
        } else {
            acc += (cur_b + cur_c) / 2;
        }
        prev_b = cur_b;
        prev_c = cur_c;
    }

    *reduction = acc;
    return ok;
}
