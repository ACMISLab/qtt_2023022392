/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3764
 * Dataset record id: teacher::codenet_90b6f0aa821ef3fc_variant_a::grounded_direct_v1
 * sample_id: codenet_90b6f0aa821ef3fc_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int fold_strided_signal(const int *src, int *state, int n, int stride, unsigned int rounds, int mod)
{
    if (src == 0 || state == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return -1;
    }

    int count = 0;
    int idx = 0;
    while (idx < n) {
        long long x = (long long)*(src + idx);
        if (x < 0) {
            x = -x;
        }
        state[count] = (int)(x % (long long)mod);
        count++;
        idx += stride;
    }

    unsigned int jump = 1U;
    while (rounds != 0U) {
        if ((rounds & 1U) != 0U) {
            int k = 0;
            while (k < count) {
                int pair = (k + (int)jump) % count;
                long long merged = (long long)state[k] + (long long)state[pair];
                merged %= (long long)mod;

                if ((merged & 1LL) == 0LL) {
                    merged = (merged + (long long)(jump % (unsigned int)mod)) % (long long)mod;
                } else {
                    merged = (merged * 3LL + 1LL) % (long long)mod;
                }

                state[k] = (int)merged;
                k++;
            }
        }

        rounds >>= 1U;
        jump = jump * 2U + 1U;
        if (jump >= (unsigned int)count) {
            jump %= (unsigned int)count;
            if (jump == 0U) {
                jump = 1U;
            }
        }
    }

    long long checksum = 0;
    int t = 0;
    while (t < count) {
        checksum += (long long)state[t];
        checksum %= (long long)mod;
        t++;
    }

    return (int)checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fold_strided_signal(const int *src, int *state, int n, int stride, unsigned int rounds, int mod)
{
    if (src == 0 || state == 0 || n <= 0 || stride <= 0 || mod <= 1) {
        return -1;
    }

    int count = (n - 1) / stride + 1;
    long long mod_ll = (long long)mod;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    uint32_t mod_u = (uint32_t)mod;
    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        const vint32m1_t sign = __riscv_vsra_vx_i32m1(vs, 31, vl);
        const vint32m1_t xored = __riscv_vxor_vv_i32m1(vs, sign, vl);
        const vint32m1_t abs_i = __riscv_vsub_vv_i32m1(xored, sign, vl);
        const vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);
        const vuint32m1_t rem = __riscv_vremu_vx_u32m1(mag, mod_u, vl);
        const vint32m1_t out = __riscv_vreinterpret_v_u32m1_i32m1(rem);
        __riscv_vse32_v_i32m1(state + i, out, vl);
        i += (int)vl;
    }

    unsigned int jump = 1U;
    while (rounds != 0U) {
        if ((rounds & 1U) != 0U) {
            int k = 0;
            while (k < count) {
                int pair = (k + (int)jump) % count;
                long long merged = (long long)state[k] + (long long)state[pair];
                merged %= mod_ll;

                if ((merged & 1LL) == 0LL) {
                    merged = (merged + (long long)(jump % (unsigned int)mod)) % mod_ll;
                } else {
                    merged = (merged * 3LL + 1LL) % mod_ll;
                }

                state[k] = (int)merged;
                k++;
            }
        }

        rounds >>= 1U;
        jump = jump * 2U + 1U;
        if (jump >= (unsigned int)count) {
            jump %= (unsigned int)count;
            if (jump == 0U) {
                jump = 1U;
            }
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int t = 0;
    while (t < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
        const vint32m1_t v32 = __riscv_vle32_v_i32m1(state + t, vl);
        const vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v32, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
        t += (int)vl;
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    const long long checksum = (long long)(__riscv_vmv_x_s_i64m1_i64(red) % (int64_t)mod_ll);
    return (int)checksum;
}
