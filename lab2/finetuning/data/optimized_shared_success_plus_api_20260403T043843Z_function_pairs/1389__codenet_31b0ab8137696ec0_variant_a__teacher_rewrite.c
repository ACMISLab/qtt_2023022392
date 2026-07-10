/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1389
 * Dataset record id: teacher::codenet_31b0ab8137696ec0_variant_a::grounded_direct_v1
 * sample_id: codenet_31b0ab8137696ec0_variant_a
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
long long stride_screened_weighted_sum(const int *values, int n, int max_step, int *mask) {
    int i;
    long long total = 0;

    if (!values || !mask || n <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    if (max_step > n - 1) {
        max_step = n - 1;
    }

    for (i = 2; i <= max_step; ++i) {
        int anchor = i - 1;
        if (mask[anchor]) {
            int j;
            int threshold = values[anchor];
            for (j = anchor + i; j < n; j += i) {
                if (values[j] <= threshold) {
                    mask[j] = 0;
                }
            }
        }
    }

    for (i = 0; i < n; ++i) {
        if (mask[i]) {
            total += (long long)values[i] * (long long)(i + 1);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_screened_weighted_sum(const int *values, int n, int max_step, int *mask)
{
    long long total = 0;

    if (!values || !mask || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(mask + i, ones, vl);
        i += (int)vl;
    }

    if (max_step > n - 1) {
        max_step = n - 1;
    }

    for (int step = 2; step <= max_step; ++step) {
        int anchor = step - 1;
        if (mask[anchor]) {
            int threshold = values[anchor];
            int j = anchor + step;
            if (j >= n) {
                continue;
            }

            ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
            const int *vbase = values + j;
            int *mbase = mask + j;

            while (j < n) {
                int remaining = (n - j + step - 1) / step;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t vv = __riscv_vlse32_v_i32m1(vbase, byte_stride, vl);
                vbool32_t kill = __riscv_vmsle_vx_i32m1_b32(vv, threshold, vl);

                vint32m1_t curm = __riscv_vlse32_v_i32m1(mbase, byte_stride, vl);
                vint32m1_t merged = __riscv_vmerge_vxm_i32m1(curm, 0, kill, vl);
                __riscv_vsse32_v_i32m1(mbase, byte_stride, merged, vl);

                int adv = (int)vl * step;
                j += adv;
                vbase += adv;
                mbase += adv;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        int remaining = n - i;
        if (remaining >= (int)vlmax) {
            vint32m1_t vval = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vlmax);
            vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(mask + i), vlmax);
            vbool32_t mkeep = __riscv_vmsne_vx_i32m1_b32(vm, 0, vlmax);
            vval = __riscv_vmerge_vxm_i32m1(vval, 0, __riscv_vmnot_m_b32(mkeep, vlmax), vlmax);

            vuint32m1_t vwt_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vlmax);
            vint32m1_t vwt = __riscv_vreinterpret_v_u32m1_i32m1(vwt_u);
            vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vval, vwt, vlmax);
            vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vlmax);
        } else {
            vbool32_t mtail = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
            vint32m1_t vm = __riscv_vle32_v_i32m1_m(mtail, (const int32_t *)(mask + i), vlmax);
            vm = __riscv_vmerge_vxm_i32m1(vm, 0, __riscv_vmnot_m_b32(mtail, vlmax), vlmax);
            vbool32_t mkeep = __riscv_vmsne_vx_i32m1_b32(vm, 0, vlmax);
            vint32m1_t vval = __riscv_vle32_v_i32m1_m(mtail, (const int32_t *)(values + i), vlmax);
            vval = __riscv_vmerge_vxm_i32m1(vval, 0, __riscv_vmnot_m_b32(mkeep, vlmax), vlmax);

            vuint32m1_t vwt_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vlmax);
            vint32m1_t vwt = __riscv_vreinterpret_v_u32m1_i32m1(vwt_u);
            vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vval, vwt, vlmax);
            vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vlmax);
            break;
        }
    }

    vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vlmax);
    total = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

    return total;
}
