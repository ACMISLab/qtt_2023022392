/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4996
 * Dataset record id: teacher::codenet_c3cd587c15423707_simple_seed::grounded_direct_v1
 * sample_id: codenet_c3cd587c15423707_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
_Bool isPrime(int p, const int *restrict primes, int primes_count) {
    _Bool is_prime = 1;
    for (int i = 0; i < primes_count && (long long)i * (long long)i <= (long long)p; ++i) {
        is_prime = (_Bool)(is_prime && (p % primes[i] != 0));
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool isPrime(int p, const int *restrict primes, int primes_count)
{
    _Bool is_prime = 1;
    int limit = primes_count;
    if (limit <= 0 || p < 0) {
        return is_prime;
    }

    {
        long long lo = 0;
        long long hi = 46340;
        long long best = 0;
        long long pp = (long long)p;
        while (lo <= hi) {
            long long mid = (lo + hi) >> 1;
            long long sq = mid * mid;
            if (sq <= pp) {
                best = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        int max_i = (int)best + 1;
        if (max_i < limit) {
            limit = max_i;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)limit);
    vint32m1_t vp = __riscv_vmv_v_x_i32m1((int32_t)p, vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < limit; i += (int)vlmax) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
        vint32m1_t vpr = __riscv_vle32_v_i32m1((const int32_t *)(primes + i), vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vp, vpr, vl);
        vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vint32m1_t vflag = __riscv_vmv_v_x_i32m1(0, vl);
        vflag = __riscv_vmerge_vxm_i32m1(vflag, 1, mdiv, vl);
        vcnt = __riscv_vadd_vv_i32m1_tu(vcnt, vcnt, vflag, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
    int32_t sum = __riscv_vmv_x_s_i32m1_i32(vsum);
    is_prime = (_Bool)(sum == 0);
    return is_prime;
}
