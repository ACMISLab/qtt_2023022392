/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4232
 * Dataset record id: teacher::codenet_a294dfb0ea58e209_variant_a::grounded_direct_v1
 * sample_id: codenet_a294dfb0ea58e209_variant_a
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
int sieve_stride_weighted_reduce(const int *arr, int n, int stride, int threshold, int *is_prime, int *prime_buf)
{
    if (n <= 2 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        is_prime[i] = (i >= 2) ? 1 : 0;
    }

    int p = 0;
    for (int i = 2; i < n; ++i) {
        if (is_prime[i]) {
            prime_buf[p++] = i;
            for (int j = i + i; j < n; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    long long sum = 0;
    for (int k = 0; k < p; ++k) {
        int idx = prime_buf[k] * stride;
        if (idx >= n) {
            continue;
        }

        int value = *(arr + idx);
        if (value >= threshold) {
            sum += value;
        } else {
            sum -= (threshold - value);
        }
    }

    return (int)sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_weighted_reduce(const int *arr, int n, int stride, int threshold, int *is_prime, int *prime_buf)
{
    if (n <= 2 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(is_prime + i, ones, vl);
        i += (int)vl;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    int p = 0;
    for (int i = 2; i < n; ++i) {
        if (is_prime[i]) {
            prime_buf[p++] = i;
            int j0 = i + i;
            if (j0 < n) {
                int count = ((n - 1) - j0) / i + 1;
                ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
                int done = 0;
                while (done < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
                    vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1(is_prime + j0 + done * i, byte_stride, zeros, vl);
                    done += (int)vl;
                }
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)p);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < p; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(p - k));

        const vuint32m1_t vprime = __riscv_vle32_v_u32m1((const uint32_t *)(prime_buf + k), vl);
        const vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vprime, (uint32_t)stride, vl);
        const vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)n, vl);
        const vuint32m1_t voff_bytes = __riscv_vsll_vx_u32m1(vidx, 2, vl);

        const vint32m1_t vval = __riscv_vluxei32_v_i32m1_m(mvalid, (const int32_t *)arr, voff_bytes, vl);

        const vbool32_t mlt_thr = __riscv_vmslt_vx_i32m1_b32(vval, threshold, vl);
        const vbool32_t msub = __riscv_vmand_mm_b32(mvalid, mlt_thr, vl);
        vint32m1_t vdelta = __riscv_vsub_vx_i32m1_m(msub, vval, threshold, vl);

        const vint64m2_t vdelta64 = __riscv_vwcvt_x_x_v_i64m2(vdelta, vl);
        vacc = __riscv_vadd_vv_i64m2_m(mvalid, vacc, vdelta64, vl);

        k += (int)vl;
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

    return (int)sum;
}
