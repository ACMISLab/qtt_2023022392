/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2278
 * Dataset record id: teacher::codenet_5268f2fc278067b8_variant_a::grounded_direct_v1
 * sample_id: codenet_5268f2fc278067b8_variant_a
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
long long reduce_stride_digit_flip(const int *data, int n, int stride, int threshold, int *selected)
{
    long long total = 0;
    int i = 0;

    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        const int *ptr = data + i * stride;
        int sign = 1;
        unsigned int mag;
        long long mapped = 0;
        long long place = 1;
        int digit_count = 0;

        if (*ptr < 0) {
            sign = -1;
            mag = (unsigned int)(-(long long)(*ptr));
        } else {
            mag = (unsigned int)(*ptr);
        }

        if (mag == 0U) {
            mapped = 0;
        } else {
            while (mag > 0U) {
                int d = (int)(mag % 10U);
                if (d == 1) {
                    d = 9;
                } else if (d == 9) {
                    d = 1;
                }
                mapped += (long long)d * place;
                place *= 10;
                mag /= 10U;
                digit_count++;
            }
        }

        mapped *= sign;

        if (mapped >= threshold) {
            total += mapped;
            if (selected != 0) {
                selected[i] = digit_count;
            }
        } else {
            total -= mapped;
            if (selected != 0) {
                selected[i] = -digit_count;
            }
        }

        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_stride_digit_flip(const int *data, int n, int stride, int threshold, int *selected)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *basep = (const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vx = __riscv_vlse32_v_i32m1(basep, byte_stride, vl);

        vbool32_t vneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vuint32m1_t ux = __riscv_vreinterpret_v_i32m1_u32m1(vx);
        vuint32m1_t mag_neg = __riscv_vrsub_vx_u32m1(ux, 0, vl);
        vuint32m1_t mag = __riscv_vmerge_vvm_u32m1(ux, mag_neg, vneg, vl);

        vuint64m2_t mapped_u = __riscv_vmv_v_x_u64m2(0, vl);
        vuint64m2_t place_u = __riscv_vmv_v_x_u64m2(1, vl);
        vint32m1_t digit_count = __riscv_vmv_v_x_i32m1(0, vl);

        while (1) {
            vbool32_t active = __riscv_vmsne_vx_u32m1_b32(mag, 0, vl);
            if (__riscv_vcpop_m_b32(active, vl) == 0) {
                break;
            }

            vuint32m1_t digit = __riscv_vremu_vx_u32m1(mag, 10, vl);
            mag = __riscv_vdivu_vx_u32m1(mag, 10, vl);

            vbool32_t is1 = __riscv_vmseq_vx_u32m1_b32(digit, 1, vl);
            vbool32_t is9 = __riscv_vmseq_vx_u32m1_b32(digit, 9, vl);
            digit = __riscv_vmerge_vxm_u32m1(digit, 9u, is1, vl);
            digit = __riscv_vmerge_vxm_u32m1(digit, 1u, is9, vl);

            vuint64m2_t digit64 = __riscv_vwcvtu_x_x_v_u64m2(digit, vl);
            vuint64m2_t term = __riscv_vmul_vv_u64m2(digit64, place_u, vl);
            mapped_u = __riscv_vadd_vv_u64m2(mapped_u, term, vl);
            place_u = __riscv_vmul_vx_u64m2(place_u, 10, vl);

            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, active, vl);
            digit_count = __riscv_vadd_vv_i32m1(digit_count, inc, vl);
        }

        vint64m2_t mapped = __riscv_vreinterpret_v_u64m2_i64m2(mapped_u);
        vint64m2_t mapped_neg_s = __riscv_vneg_v_i64m2(mapped, vl);
        mapped = __riscv_vmerge_vvm_i64m2(mapped, mapped_neg_s, vneg, vl);

        vbool32_t ge = __riscv_vmsge_vx_i64m2_b32(mapped, (int64_t)threshold, vl);
        vint64m2_t contrib = __riscv_vmerge_vvm_i64m2(mapped_neg_s, mapped, ge, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, contrib, vl);

        if (selected != 0) {
            vint32m1_t neg_count = __riscv_vneg_v_i32m1(digit_count, vl);
            vint32m1_t out = __riscv_vmerge_vvm_i32m1(neg_count, digit_count, ge, vl);
            __riscv_vse32_v_i32m1((int32_t *)(selected + i), out, vl);
        }

        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
}
