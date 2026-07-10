/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2759
 * Dataset record id: teacher::codenet_65f4be60c617b4a1_variant_a::grounded_direct_v1
 * sample_id: codenet_65f4be60c617b4a1_variant_a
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
long long sieve_gated_stride_sum(int limit, unsigned char *prime, const int *input, int *output, int stride) {
    if (limit < 2 || stride <= 0 || prime == 0 || input == 0 || output == 0) {
        return 0;
    }

    for (int i = 0; i <= limit; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i <= limit / i; ++i) {
        if (prime[i]) {
            for (int j = i * i; j <= limit; j += i) {
                prime[j] = 0;
            }
        }
    }

    long long sum = 0;
    for (int idx = 0; idx <= limit; idx += stride) {
        int v = input[idx];
        if (prime[idx]) {
            int adjusted = (v >= 0) ? v : -v;
            output[idx] = adjusted;
        } else if ((idx & 1) == 0) {
            output[idx] = v / 2;
        } else {
            output[idx] = -v;
        }
        sum += (long long)output[idx];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sieve_gated_stride_sum(int limit, unsigned char *prime, const int *input, int *output, int stride)
{
    if (limit < 2 || stride <= 0 || prime == 0 || input == 0 || output == 0) {
        return 0;
    }

    for (int i = 0; i <= limit; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i <= limit / i; ++i) {
        if (prime[i]) {
            for (int j = i * i; j <= limit; j += i) {
                prime[j] = 0;
            }
        }
    }

    const ptrdiff_t io_stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const ptrdiff_t prime_stride_bytes = (ptrdiff_t)stride;
    const size_t count = (size_t)(limit / stride + 1);

    size_t vlmax = __riscv_vsetvl_e64m2(count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int idx = 0;
    size_t remaining = count;
    const int stride_parity = stride & 1;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t vin = __riscv_vlse32_v_i32m1(input + idx, io_stride_bytes, vl);

        size_t vl8 = __riscv_vsetvl_e8mf4(vl);
        vuint8mf4_t vprime = __riscv_vlse8_v_u8mf4(prime + idx, prime_stride_bytes, vl8);
        vbool32_t mprime = __riscv_vmsne_vx_u8mf4_b32(vprime, 0, vl8);
        vbool32_t mnotprime = __riscv_vmseq_vx_u8mf4_b32(vprime, 0, vl8);

        vl = __riscv_vsetvl_e32m1(vl8);

        const int idx_parity = idx & 1;
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vlane1 = __riscv_vand_vx_u32m1(vid, 1, vl);

        vbool32_t mall_true = __riscv_vmsne_vx_u32m1_b32(vlane1, 2, vl);
        vbool32_t mall_false = __riscv_vmseq_vx_u32m1_b32(vlane1, 2, vl);

        vbool32_t meven;
        if (stride_parity == 0) {
            meven = (idx_parity == 0) ? mall_true : mall_false;
        } else {
            meven = __riscv_vmseq_vx_u32m1_b32(vlane1, (uint32_t)idx_parity, vl);
        }

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vin, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vin, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vin, vneg, mneg, vl);

        vint32m1_t vshr = __riscv_vsra_vx_i32m1(vin, 1, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vin, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);
        vbool32_t mneg_odd = __riscv_vmand_mm_b32(mneg, modd, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vadd1 = __riscv_vmerge_vxm_i32m1(vzero, 1, mneg_odd, vl);
        vint32m1_t vdiv2 = __riscv_vadd_vv_i32m1(vshr, vadd1, vl);

        vbool32_t mnp_even = __riscv_vmand_mm_b32(mnotprime, meven, vl);

        vint32m1_t vout = vneg;
        vout = __riscv_vmerge_vvm_i32m1(vout, vdiv2, mnp_even, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vabs, mprime, vl);

        __riscv_vsse32_v_i32m1(output + idx, io_stride_bytes, vout, vl);

        size_t vl64 = __riscv_vsetvl_e64m2(vl);
        vint64m2_t vout64 = __riscv_vwadd_vx_i64m2(vout, 0, vl64);
        vsum = __riscv_vadd_vv_i64m2(vsum, vout64, vl64);

        idx += (int)vl * stride;
        remaining -= vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    int64_t lanes[vlmax];
    __riscv_vse64_v_i64m2(lanes, vsum, vlmax);

    long long sum = 0;
    for (size_t i_lane = 0; i_lane < vlmax; ++i_lane) {
        sum += (long long)lanes[i_lane];
    }

    return sum;
}
