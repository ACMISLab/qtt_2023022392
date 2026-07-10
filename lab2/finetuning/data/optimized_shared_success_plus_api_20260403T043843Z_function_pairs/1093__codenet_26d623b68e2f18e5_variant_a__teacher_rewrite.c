/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1093
 * Dataset record id: teacher::codenet_26d623b68e2f18e5_variant_a::grounded_direct_v1
 * sample_id: codenet_26d623b68e2f18e5_variant_a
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
int reduce_digits_with_stride(const int *input, int length, int stride, int gate, int *output)
{
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int reduced_sum = 0;

    while (i < length) {
        long long v = (long long)input[i * stride];
        if (v < 0) {
            v = -v;
        }

        unsigned int x = (unsigned int)v;
        int digits[10];
        int count = 0;

        if (x == 0u) {
            digits[count++] = 0;
        } else {
            while (x != 0u && count < 10) {
                digits[count++] = (int)(x % 10u);
                x /= 10u;
            }
        }

        int score = 0;
        int p = count - 1;
        while (p >= 0) {
            int d = digits[p];
            if ((d & 1) == 0) {
                score += d;
            } else {
                score -= d;
            }
            p--;
        }

        if (score > gate) {
            output[i] = score - gate;
            reduced_sum += output[i];
        } else if (score < -gate) {
            output[i] = score + gate;
            reduced_sum += -output[i];
        } else {
            output[i] = 0;
        }

        i++;
    }

    return reduced_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_digits_with_stride(const int *input, int length, int stride, int gate, int *output)
{
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    int i = 0;

    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vin = __riscv_vlse32_v_i32m1((const int32_t *)(input + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);

        vbool32_t mneg_in = __riscv_vmslt_vx_i32m1_b32(vin, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vin, vl);
        vint32m1_t vabs_i32 = __riscv_vmerge_vvm_i32m1(vin, vneg, mneg_in, vl);
        vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i32);

        vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vl);
        for (int iter = 0; iter < 10; ++iter) {
            vuint32m1_t digit = __riscv_vremu_vx_u32m1(x, 10u, vl);
            x = __riscv_vdivu_vx_u32m1(x, 10u, vl);

            vint32m1_t dd = __riscv_vreinterpret_v_u32m1_i32m1(digit);
            vuint32m1_t oddbit = __riscv_vand_vx_u32m1(digit, 1u, vl);
            vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(oddbit, 0u, vl);
            vint32m1_t vneg_dd = __riscv_vneg_v_i32m1(dd, vl);
            vint32m1_t dsigned = __riscv_vmerge_vvm_i32m1(dd, vneg_dd, modd, vl);
            vscore = __riscv_vadd_vv_i32m1(vscore, dsigned, vl);
        }

        int neg_gate = -gate;
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vscore, gate, vl);
        vbool32_t mneg_score = __riscv_vmslt_vx_i32m1_b32(vscore, neg_gate, vl);

        vint32m1_t vtmp_neg = __riscv_vadd_vx_i32m1(vscore, gate, vl);
        vint32m1_t vtmp_pos = __riscv_vsub_vx_i32m1(vscore, gate, vl);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vtmp_neg, mneg_score, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vtmp_pos, mpos, vl);
        __riscv_vse32_v_i32m1((int32_t *)(output + i), vout, vl);

        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg_contrib = __riscv_vneg_v_i32m1(vtmp_neg, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vneg_contrib, mneg_score, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vtmp_pos, mpos, vl);

        vint64m2_t vcontrib64 = __riscv_vsext_vf2_i64m2(vcontrib, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib64, vl);

        i += (int)vl;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    int64_t sum = __riscv_vmv_x_s_i64m1_i64(vsum);
    return (int)sum;
}
