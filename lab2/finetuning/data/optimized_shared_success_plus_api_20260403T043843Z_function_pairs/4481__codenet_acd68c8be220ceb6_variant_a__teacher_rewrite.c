/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4481
 * Dataset record id: teacher::codenet_acd68c8be220ceb6_variant_a::grounded_direct_v1
 * sample_id: codenet_acd68c8be220ceb6_variant_a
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
int stride_conditional_mix(const int *input, int *output, int n, int stride, int mod, unsigned int seed) {
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    int i = 0;
    long long total = 0;
    while (i < n) {
        int idx = i * stride;
        long long x = input[idx] % mod;
        if (x < 0) {
            x += mod;
        }

        unsigned int bits = seed + (unsigned int)(i * 3 + 1);
        bits ^= (unsigned int)(input[idx] & 31);
        if (bits == 0u) {
            bits = 1u;
        }

        long long factor = (x + i + 2) % mod;
        if (factor < 0) {
            factor += mod;
        }

        long long accum = 1 % mod;
        while (bits > 0u) {
            if ((bits & 1u) != 0u) {
                accum = (accum * factor) % mod;
            }
            factor = (factor * factor + i + 1) % mod;
            bits >>= 1;
        }

        long long v = (x + accum) % mod;
        if ((input[idx] & 1) == 0) {
            output[idx] = (int)v;
        } else if (v == 0) {
            output[idx] = 0;
        } else {
            output[idx] = (int)(mod - v);
        }

        total += output[idx];
        i++;
    }

    total %= mod;
    if (total < 0) {
        total += mod;
    }
    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_mix(const int *input, int *output, int n, int stride, int mod, unsigned int seed)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return 0;
    }

    const int64_t mod64 = (int64_t)mod;
    const ptrdiff_t elem_stride = (ptrdiff_t)stride;
    const ptrdiff_t byte_stride = elem_stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int *base_in = input + (ptrdiff_t)i * elem_stride;
        int *base_out = output + (ptrdiff_t)i * elem_stride;

        vint32m1_t vin = __riscv_vlse32_v_i32m1((const int32_t *)base_in, byte_stride, vl);

        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vin, mod, vl);
        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vrem, 0, vl);
        vint32m1_t vrem_plus = __riscv_vadd_vx_i32m1(vrem, mod, vl);
        vint32m1_t vx32 = __riscv_vmerge_vvm_i32m1(vrem, vrem_plus, neg, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vin, 1, vl);
        vbool32_t even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vj_u32 = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t vj32 = __riscv_vreinterpret_v_u32m1_i32m1(vj_u32);
        vint64m2_t vj64 = __riscv_vwadd_vx_i64m2(vj32, 0, vl);
        vint64m2_t vj64_p1 = __riscv_vadd_vx_i64m2(vj64, 1, vl);

        vint64m2_t vbits = __riscv_vmul_vx_i64m2(vj64, 3, vl);
        vbits = __riscv_vadd_vx_i64m2(vbits, (int64_t)seed + 1, vl);
        vbits = __riscv_vand_vx_i64m2(vbits, 0xFFFFFFFFLL, vl);
        vint32m1_t vin31_32 = __riscv_vand_vx_i32m1(vin, 31, vl);
        vint64m2_t vin31_64 = __riscv_vwadd_vx_i64m2(vin31_32, 0, vl);
        vbits = __riscv_vxor_vv_i64m2(vbits, vin31_64, vl);
        vbits = __riscv_vand_vx_i64m2(vbits, 0xFFFFFFFFLL, vl);
        vbool32_t bits_zero = __riscv_vmseq_vx_i64m2_b32(vbits, 0, vl);
        vint64m2_t vone64 = __riscv_vmv_v_x_i64m2(1, vl);
        vbits = __riscv_vmerge_vvm_i64m2(vbits, vone64, bits_zero, vl);

        vint64m2_t vx64 = __riscv_vwadd_vx_i64m2(vx32, 0, vl);
        vint64m2_t vfactor = __riscv_vadd_vv_i64m2(vx64, vj64, vl);
        vfactor = __riscv_vadd_vx_i64m2(vfactor, 2, vl);
        vfactor = __riscv_vrem_vx_i64m2(vfactor, mod64, vl);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(1, vl);

        for (int iter = 0; iter < 32; ++iter) {
            vint64m2_t vbit1 = __riscv_vand_vx_i64m2(vbits, 1, vl);
            vbool32_t bit1 = __riscv_vmsne_vx_i64m2_b32(vbit1, 0, vl);

            vint64m2_t vprod = __riscv_vmul_vv_i64m2(vacc, vfactor, vl);
            vprod = __riscv_vrem_vx_i64m2(vprod, mod64, vl);
            vacc = __riscv_vmerge_vvm_i64m2(vacc, vprod, bit1, vl);

            vfactor = __riscv_vmul_vv_i64m2(vfactor, vfactor, vl);
            vfactor = __riscv_vadd_vv_i64m2(vfactor, vj64_p1, vl);
            vfactor = __riscv_vrem_vx_i64m2(vfactor, mod64, vl);

            vbits = __riscv_vsra_vx_i64m2(vbits, 1, vl);
        }

        vint64m2_t vres = __riscv_vadd_vv_i64m2(vx64, vacc, vl);
        vres = __riscv_vrem_vx_i64m2(vres, mod64, vl);

        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        vbool32_t v_nonzero = __riscv_vmsne_vx_i64m2_b32(vres, 0, vl);
        vint64m2_t vmod_minus = __riscv_vrsub_vx_i64m2(vres, mod64, vl);
        vint64m2_t vodd = __riscv_vmerge_vvm_i64m2(vzero64, vmod_minus, v_nonzero, vl);
        vint64m2_t vout64 = __riscv_vmerge_vvm_i64m2(vodd, vres, even, vl);

        vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vout64, vl);

        vint32m1_t vout32 = __riscv_vnclip_wx_i32m1(vout64, 0, 0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)base_out, byte_stride, vout32, vl);

        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
    int64_t total_buf[1];
    __riscv_vse64_v_i64m1(total_buf, vred, 1);

    long long total = (long long)total_buf[0];
    total %= (long long)mod;
    if (total < 0) {
        total += mod;
    }
    return (int)total;
}
