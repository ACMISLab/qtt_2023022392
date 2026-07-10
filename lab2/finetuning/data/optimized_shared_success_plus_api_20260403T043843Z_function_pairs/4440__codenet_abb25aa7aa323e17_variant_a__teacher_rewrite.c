/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4440
 * Dataset record id: teacher::codenet_abb25aa7aa323e17_variant_a::grounded_direct_v1
 * sample_id: codenet_abb25aa7aa323e17_variant_a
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
long long accumulate_stride_penalties(const int *signal, int n, int *penalty) {
    if (signal == 0 || penalty == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        penalty[i] = 0;
    }

    long long total = 0;

    for (int i = 1; i < n; ++i) {
        int base = signal[i];
        if (base > 1 && (base & 1) != 0) {
            for (int j = i + i; j < n; j += i) {
                int diff = signal[j] - base;
                if (diff < 0) {
                    diff = -diff;
                }
                if (diff > 0) {
                    penalty[j] += diff;
                    if (penalty[j] > signal[j]) {
                        total += (long long)(penalty[j] - signal[j]);
                    }
                }
            }
        }
    }

    for (int k = 0; k < n; k += 4) {
        if (penalty[k] > 0) {
            total += penalty[k];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_stride_penalties(const int *signal, int n, int *penalty)
{
    if (signal == 0 || penalty == 0 || n <= 0) {
        return 0;
    }

    for (int i0 = 0; i0 < n;) {
        size_t vl0 = __riscv_vsetvl_e32m1((size_t)(n - i0));
        __riscv_vse32_v_i32m1(penalty + i0, __riscv_vmv_v_x_i32m1(0, vl0), vl0);
        i0 += (int)vl0;
    }

    long long total = 0;
    const size_t vlmax_e32 = __riscv_vsetvlmax_e32m1();

    for (int i = 1; i < n; ++i) {
        int base = signal[i];
        if (base > 1 && (base & 1) != 0) {
            const ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            int j = i + i;

            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax_e32);

            while (j < n) {
                size_t remain = (size_t)((n - j + i - 1) / i);
                size_t vl = __riscv_vsetvl_e32m1(remain);

                vint32m1_t vsig = __riscv_vlse32_v_i32m1(signal + j, stride_bytes, vl);
                vint32m1_t vpen = __riscv_vlse32_v_i32m1(penalty + j, stride_bytes, vl);

                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vsig, base, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vabsdiff = __riscv_vneg_v_i32m1_m(mneg, vdiff, vl);
                vint32m1_t vnew_pen = __riscv_vadd_vv_i32m1(vpen, vabsdiff, vl);

                __riscv_vsse32_v_i32m1(penalty + j, stride_bytes, vnew_pen, vl);

                vbool32_t mnonzero = __riscv_vmsgt_vx_i32m1_b32(vabsdiff, 0, vl);
                vbool32_t mgt = __riscv_vmsgt_vv_i32m1_b32(vnew_pen, vsig, vl);
                vbool32_t madd = __riscv_vmand_mm_b32(mnonzero, mgt, vl);

                vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vnew_pen, vsig, vl);
                vacc = __riscv_vadd_vv_i64m2_m(madd, vacc, __riscv_vsext_vf2_i64m2(vdelta, vl), vl);

                j += (int)(vl * (size_t)i);
            }

            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax_e32);
            total += (long long)__riscv_vmv_x_s_i64m1_i64(red);
        }
    }

    {
        const int count = (n + 3) / 4;
        const ptrdiff_t stride4_bytes = (ptrdiff_t)4 * (ptrdiff_t)sizeof(int);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax_e32);

        for (int idx = 0; idx < count;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
            vint32m1_t vpen = __riscv_vlse32_v_i32m1(penalty + (ptrdiff_t)idx * 4, stride4_bytes, vl);
            vint32m1_t vpos = __riscv_vmax_vx_i32m1(vpen, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(vpos, vl), vl);
            idx += (int)vl;
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax_e32);
        total += (long long)__riscv_vmv_x_s_i64m1_i64(red);
    }

    return total;
}
