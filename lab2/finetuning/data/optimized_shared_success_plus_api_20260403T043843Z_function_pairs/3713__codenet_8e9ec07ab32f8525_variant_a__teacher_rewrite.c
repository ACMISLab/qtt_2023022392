/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3713
 * Dataset record id: teacher::codenet_8e9ec07ab32f8525_variant_a::grounded_direct_v1
 * sample_id: codenet_8e9ec07ab32f8525_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int strided_gcd_reduce(const int *input, int *output, int n, int stride, int ref) {
    if (input == 0 || output == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    long long ref_abs = ref;
    if (ref_abs < 0) {
        ref_abs = -ref_abs;
    }

    int total = 0;

    while (i < n) {
        int v = input[i];
        long long a = v;
        if (a < 0) {
            a = -a;
        }

        long long b = ref_abs;
        long long g = 1;

        if (a == 0) {
            g = (b == 0) ? 1 : b;
        } else if (b == 0) {
            g = a;
        } else {
            if (a < b) {
                long long t = a;
                a = b;
                b = t;
            }

            int running = 1;
            while (running) {
                long long c = a % b;
                if (c == 0) {
                    g = b;
                    running = 0;
                } else {
                    a = b;
                    b = c;
                }
            }
        }

        int reduced = (int)(v / g);
        if ((reduced & 1) == 0) {
            output[i] = reduced;
            total += reduced;
        } else {
            output[i] = reduced - 1;
            total += output[i];
        }

        i += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_gcd_reduce(const int *input, int *output, int n, int stride, int ref)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long ref_abs = (long long)ref;
    if (ref_abs < 0) {
        ref_abs = -ref_abs;
    }

    const int count = (n - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    if (ref_abs == 0) {
        for (int idx = 0; idx < count; idx += (int)vlmax) {
            const int rem = count - idx;
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

            const int *in_base = input + (ptrdiff_t)idx * (ptrdiff_t)stride;
            int *out_base = output + (ptrdiff_t)idx * (ptrdiff_t)stride;

            vint32m1_t vin = __riscv_vlse32_v_i32m1_m(m, in_base, byte_stride, vlmax);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vin, 0, vlmax);

            vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vlmax);
            vout = __riscv_vmerge_vxm_i32m1(vout, -2, m_neg, vlmax);

            __riscv_vsse32_v_i32m1_m(m, out_base, byte_stride, vout, vlmax);
            vout = __riscv_vmerge_vxm_i32m1(vout, 0, __riscv_vmnot_m_b32(m, vlmax), vlmax);
            vtotal = __riscv_vadd_vv_i32m1(vtotal, vout, vlmax);
        }
    } else {
        const vuint32m1_t vb_init = __riscv_vmv_v_x_u32m1((uint32_t)ref_abs, vlmax);
        const vbool32_t m_valid0 = __riscv_vmnot_m_b32(__riscv_vmnot_m_b32(__riscv_vmsne_vx_u32m1_b32(vb_init, 0, vlmax), vlmax), vlmax);
        (void)m_valid0;

        for (int idx = 0; idx < count; idx += (int)vlmax) {
            const int rem = count - idx;
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            const vbool32_t m_not = __riscv_vmnot_m_b32(m, vlmax);

            const int *in_base = input + (ptrdiff_t)idx * (ptrdiff_t)stride;
            int *out_base = output + (ptrdiff_t)idx * (ptrdiff_t)stride;

            vint32m1_t vin = __riscv_vlse32_v_i32m1_m(m, in_base, byte_stride, vlmax);
            vin = __riscv_vmerge_vxm_i32m1(vin, 0, m_not, vlmax);

            vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(vin, 0, vlmax);
            vuint32m1_t uvin = __riscv_vreinterpret_v_i32m1_u32m1(vin);
            vuint32m1_t uvin_neg = __riscv_vrsub_vx_u32m1(uvin, 0, vlmax);
            vuint32m1_t a = __riscv_vmerge_vvm_u32m1(uvin, uvin_neg, vneg, vlmax);
            vuint32m1_t b = vb_init;

            for (;;) {
                vbool32_t a_nz = __riscv_vmsne_vx_u32m1_b32(a, 0, vlmax);
                vbool32_t b_nz = __riscv_vmsne_vx_u32m1_b32(b, 0, vlmax);
                vbool32_t active = __riscv_vmand_mm_b32(a_nz, b_nz, vlmax);
                if (__riscv_vfirst_m_b32(active, vlmax) < 0) {
                    break;
                }

                vbool32_t a_gt_b = __riscv_vmsgtu_vv_u32m1_b32(a, b, vlmax);
                vbool32_t do_a = __riscv_vmand_mm_b32(active, a_gt_b, vlmax);
                vbool32_t do_b = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(a_gt_b, vlmax), vlmax);

                a = __riscv_vremu_vv_u32m1_m(do_a, a, b, vlmax);
                b = __riscv_vremu_vv_u32m1_m(do_b, b, a, vlmax);
            }

            vuint32m1_t g_u32 = __riscv_vadd_vv_u32m1(a, b, vlmax);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vin, vlmax);
            vuint64m2_t g64u = __riscv_vzext_vf2_u64m2(g_u32, vlmax);
            vint64m2_t g64 = __riscv_vreinterpret_v_u64m2_i64m2(g64u);
            vint64m2_t q64 = __riscv_vdiv_vv_i64m2(v64, g64, vlmax);
            vint32m1_t reduced = __riscv_vnsra_wx_i32m1(q64, 0, vlmax);

            vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(reduced, 1, vlmax), 0, vlmax);
            vint32m1_t reduced_m1 = __riscv_vsub_vx_i32m1(reduced, 1, vlmax);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(reduced, reduced_m1, odd, vlmax);
            vout = __riscv_vmerge_vxm_i32m1(vout, 0, m_not, vlmax);

            __riscv_vsse32_v_i32m1_m(m, out_base, byte_stride, vout, vlmax);
            vtotal = __riscv_vadd_vv_i32m1(vtotal, vout, vlmax);
        }
    }

    vint32m1_t init = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vtotal, init, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
