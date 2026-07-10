/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4556
 * Dataset record id: teacher::codenet_b0076933c55ca3d8_variant_a::grounded_direct_v1
 * sample_id: codenet_b0076933c55ca3d8_variant_a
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
long long reduce_stride_primes(const int *arr, int n, int stride, int *state) {
    long long sum = 0;
    int k = 0;

    if (!arr || !state || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int idx = 0; idx < n; idx += stride) {
        long long v = (long long)*(arr + idx);
        long long x = v < 0 ? -v : v;
        int is_prime = x >= 2 ? 1 : 0;

        for (long long d = 2; d * d <= x; ++d) {
            if (x % d == 0) {
                is_prime = 0;
                break;
            }
        }

        if (is_prime) {
            sum += v;
            state[k] = 1;
        } else {
            if ((k & 1) == 0) {
                sum -= x;
            }
            state[k] = 0;
        }
        ++k;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_stride_primes(const int *arr, int n, int stride, int *state)
{
    if (!arr || !state || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int idx = 0;
    int k = 0;

    while (idx < n) {
        int remaining = ((n - 1 - idx) / stride) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vin = __riscv_vlse32_v_i32m1(arr + idx, byte_stride, vl);

        const vint32m1_t sign32 = __riscv_vsra_vx_i32m1(vin, 31, vl);
        const vint32m1_t abs32 =
            __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vin, sign32, vl), sign32, vl);

        const vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vin, 0, vl);
        const vint64m2_t sign64 = __riscv_vsra_vx_i64m2(v64, 63, vl);
        const vint64m2_t abs64 = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(v64, sign64, vl), sign64, vl);

        const vbool32_t ge2 = __riscv_vmsgt_vx_i32m1_b32(abs32, 1, vl);
        const vbool32_t eq2 = __riscv_vmseq_vx_i32m1_b32(abs32, 2, vl);
        const vint32m1_t lsb = __riscv_vand_vx_i32m1(abs32, 1, vl);
        const vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(lsb, 0, vl);
        const vbool32_t ge2_odd = __riscv_vmand_mm_b32(ge2, odd, vl);

        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vl);

        vint32m1_t prime_flag = __riscv_vmv_v_x_i32m1(0, vl);
        prime_flag = __riscv_vmerge_vvm_i32m1(prime_flag, vone32, eq2, vl);
        prime_flag = __riscv_vmerge_vvm_i32m1(prime_flag, vone32, ge2_odd, vl);

        for (int32_t d = 3;; d += 2) {
            const long long d2m1 = (long long)d * (long long)d - 1;
            const vbool32_t active =
                __riscv_vmand_mm_b32(__riscv_vmsne_vx_i32m1_b32(prime_flag, 0, vl),
                                     __riscv_vmsgt_vx_i64m2_b32(abs64, d2m1, vl), vl);
            if (__riscv_vcpop_m_b32(active, vl) == 0) {
                break;
            }

            const vint32m1_t q = __riscv_vdiv_vx_i32m1(abs32, d, vl);
            const vint32m1_t prod = __riscv_vmul_vx_i32m1(q, d, vl);
            const vint32m1_t rem = __riscv_vsub_vv_i32m1(abs32, prod, vl);
            const vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            const vbool32_t composite = __riscv_vmand_mm_b32(active, div0, vl);
            prime_flag = __riscv_vmerge_vvm_i32m1(prime_flag, vzero32, composite, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(state + k), prime_flag, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
        const vbool32_t keven =
            __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(vk, 1u, vl), 0u, vl);
        const vbool32_t not_prime = __riscv_vmseq_vx_i32m1_b32(prime_flag, 0, vl);
        const vbool32_t nonprime_even = __riscv_vmand_mm_b32(keven, not_prime, vl);

        const vint64m2_t negabs64 = __riscv_vsub_vv_i64m2(__riscv_vmv_v_x_i64m2(0, vl), abs64, vl);

        vint64m2_t vchunk = __riscv_vmv_v_x_i64m2(0, vl);
        vchunk = __riscv_vadd_vv_i64m2_m(__riscv_vmsne_vx_i32m1_b32(prime_flag, 0, vl), vchunk, v64, vl);
        vchunk = __riscv_vadd_vv_i64m2_m(nonprime_even, vchunk, negabs64, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vchunk, vl);

        idx += (int)vl * stride;
        k += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    return __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax));
}
