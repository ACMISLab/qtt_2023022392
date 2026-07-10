/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6534
 * Dataset record id: teacher::codenet_1dde06f8cf8fe3bc_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1dde06f8cf8fe3bc_variant_a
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
int reduce_unmasked_segments(const int *stride_list, int stride_count,
                             const int *input, int n,
                             unsigned char *mask, int threshold)
{
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 0;
    }

    for (int i = 0; i < stride_count; ++i) {
        int step = stride_list[i];
        if (step <= 0) {
            continue;
        }
        for (int j = step - 1; j < n; j += step) {
            if (input[j] > threshold) {
                mask[j] = 1;
            }
        }
    }

    int sum = 0;
    for (int i = 0; i < n; ++i) {
        if (mask[i] == 0) {
            sum += input[i];
        } else if (input[i] < 0) {
            sum += (-input[i]) / 2;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_unmasked_segments(const int *stride_list, int stride_count, const int *input, int n, unsigned char *mask, int threshold)
{
    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(mask + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < stride_count; ++i) {
        int step = stride_list[i];
        if (step <= 0) {
            continue;
        }

        int start = step - 1;
        if (start >= n) {
            continue;
        }
        int count = ((n - 1 - start) / step) + 1;
        ptrdiff_t in_byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
        ptrdiff_t mask_byte_stride = (ptrdiff_t)step;

        for (int k = 0; k < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            const int *base = input + start + k * step;
            vint32m1_t vs = __riscv_vlse32_v_i32m1(base, in_byte_stride, vl);
            vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vs, threshold, vl);
            unsigned char *mask_base = mask + start + k * step;
            vuint8mf4_t vold = __riscv_vlse8_v_u8mf4(mask_base, mask_byte_stride, vl);
            vuint8mf4_t vzero8 = __riscv_vmv_v_x_u8mf4(0, vl);
            vuint8mf4_t vset = __riscv_vmerge_vxm_u8mf4(vzero8, 1, gt, vl);
            vuint8mf4_t vnew = __riscv_vor_vv_u8mf4(vold, vset, vl);
            __riscv_vsse8_v_u8mf4(mask_base, mask_byte_stride, vnew, vl);

            k += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int vlmax_i = (int)vlmax;
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    int limit = n - (n % vlmax_i);
    for (; i < limit; i += vlmax_i) {
        vint32m1_t vin = __riscv_vle32_v_i32m1(input + i, vlmax);
        vuint8mf4_t vmask = __riscv_vle8_v_u8mf4(mask + i, vlmax);
        vbool32_t munmasked = __riscv_vmseq_vx_u8mf4_b32(vmask, 0, vlmax);
        vbool32_t mmasked = __riscv_vmnot_m_b32(munmasked, vlmax);

        vint32m1_t vunmasked = __riscv_vmerge_vvm_i32m1(vzero32, vin, munmasked, vlmax);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vin, 0, vlmax);
        vbool32_t mmasked_neg = __riscv_vmand_mm_b32(mmasked, mneg, vlmax);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vin, vlmax);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vneg, 1, vlmax);
        vint32m1_t vmasked_neg = __riscv_vmerge_vvm_i32m1(vzero32, vhalf, mmasked_neg, vlmax);

        vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vunmasked, vmasked_neg, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < n; ++i) {
        int value = input[i];
        if (mask[i] == 0) {
            sum += value;
        } else if (value < 0) {
            sum += (-value) / 2;
        }
    }

    return sum;
}
