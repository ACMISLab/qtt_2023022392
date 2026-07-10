/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2874
 * Dataset record id: teacher::codenet_69c54aa00fb092d4_variant_a::grounded_direct_v1
 * sample_id: codenet_69c54aa00fb092d4_variant_a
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
int build_stride_conditional_products(
    const int *input,
    int length,
    int stride,
    int mod,
    int *left_exclusive,
    int *right_exclusive,
    int *output)
{
    if (input == 0 || left_exclusive == 0 || right_exclusive == 0 || output == 0 ||
        length <= 0 || stride <= 0 || mod <= 1) {
        return -1;
    }

    long long acc = 1;
    for (int i = 0; i < length; ++i) {
        int x = input[i * stride] % mod;
        if (x < 0) {
            x += mod;
        }
        left_exclusive[i] = (int)acc;
        acc = (acc * (x + 1)) % mod;
        output[i] = (x & 1);
    }

    acc = 1;
    for (int i = length - 1; i >= 0; --i) {
        int x = input[i * stride] % mod;
        if (x < 0) {
            x += mod;
        }
        right_exclusive[i] = (int)acc;
        acc = (acc * (x + 1)) % mod;
        if (x == 0) {
            output[i] = 2;
        }
    }

    long long checksum = 0;
    for (int i = 0; i < length; ++i) {
        long long v = ((long long)left_exclusive[i] * right_exclusive[i]) % mod;
        if (output[i] == 1) {
            v = (v + i) % mod;
        } else if (output[i] == 2) {
            v = (v * 2) % mod;
        }
        output[i] = (int)v;
        if ((i & 1) == 0) {
            checksum += v;
        } else {
            checksum -= v;
        }
        checksum %= mod;
        if (checksum < 0) {
            checksum += mod;
        }
    }

    return (int)checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_conditional_products(const int *input, int length, int stride, int mod,
                                      int *left_exclusive, int *right_exclusive, int *output)
{
    if (input == 0 || left_exclusive == 0 || right_exclusive == 0 || output == 0 ||
        length <= 0 || stride <= 0 || mod <= 1) {
        return -1;
    }

    long long acc = 1;
    const int *pin = input;
    for (int i = 0; i < length; ++i) {
        int x = (*pin) % mod;
        if (x < 0) {
            x += mod;
        }
        left_exclusive[i] = (int)acc;
        acc = (acc * (long long)(x + 1)) % mod;
        output[i] = (x & 1);
        pin += stride;
    }

    acc = 1;
    pin = input + (ptrdiff_t)(length - 1) * (ptrdiff_t)stride;
    for (int i = length - 1; i >= 0; --i) {
        int x = (*pin) % mod;
        if (x < 0) {
            x += mod;
        }
        right_exclusive[i] = (int)acc;
        acc = (acc * (long long)(x + 1)) % mod;
        if (x == 0) {
            output[i] = 2;
        }
        pin -= stride;
    }

    const long long modll = (long long)mod;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < length; i += (int)vlmax) {
        const int rem = length - i;
        const vbool32_t mact = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        const vint32m1_t vleft =
            __riscv_vle32_v_i32m1_m(mact, (const int32_t *)(left_exclusive + i), vlmax);
        const vint32m1_t vright =
            __riscv_vle32_v_i32m1_m(mact, (const int32_t *)(right_exclusive + i), vlmax);
        const vint32m1_t vtag =
            __riscv_vle32_v_i32m1_m(mact, (const int32_t *)(output + i), vlmax);

        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vleft, vright, vlmax);
        vint64m2_t v = __riscv_vrem_vx_i64m2(vprod, modll, vlmax);

        vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(vtag, 1, vlmax);
        vbool32_t m2 = __riscv_vmseq_vx_i32m1_b32(vtag, 2, vlmax);
        m1 = __riscv_vmand_mm_b32(m1, mact, vlmax);
        m2 = __riscv_vmand_mm_b32(m2, mact, vlmax);

        const vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vlmax);
        const vint32m1_t vidx_i = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
        const vint64m2_t vidx64 = __riscv_vwmul_vx_i64m2(vidx_i, 1, vlmax);

        v = __riscv_vadd_vv_i64m2_m(m1, v, vidx64, vlmax);
        v = __riscv_vrem_vx_i64m2(v, modll, vlmax);

        v = __riscv_vadd_vv_i64m2_m(m2, v, v, vlmax);
        v = __riscv_vrem_vx_i64m2(v, modll, vlmax);

        const vint32m1_t vout = __riscv_vncvt_x_x_w_i32m1(v, vlmax);
        __riscv_vse32_v_i32m1_m(mact, (int32_t *)(output + i), vout, vlmax);

        const vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vidx_u, 1u, vlmax);
        vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vlsb, 0u, vlmax);
        vbool32_t modd = __riscv_vmseq_vx_u32m1_b32(vlsb, 1u, vlmax);
        meven = __riscv_vmand_mm_b32(meven, mact, vlmax);
        modd = __riscv_vmand_mm_b32(modd, mact, vlmax);

        vacc = __riscv_vadd_vv_i64m2_m(meven, vacc, v, vlmax);
        vacc = __riscv_vsub_vv_i64m2_m(modd, vacc, v, vlmax);
        vacc = __riscv_vrem_vx_i64m2(vacc, modll, vlmax);
    }

    __riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    long long checksum = __riscv_vmv_x_s_i64m1_i64(vsum);

    checksum %= mod;
    if (checksum < 0) {
        checksum += mod;
    }
    return (int)checksum;
}
