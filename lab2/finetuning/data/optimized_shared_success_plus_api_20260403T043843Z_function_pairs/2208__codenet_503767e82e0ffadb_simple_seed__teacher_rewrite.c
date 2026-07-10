/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2208
 * Dataset record id: teacher::codenet_503767e82e0ffadb_simple_seed::grounded_direct_v1
 * sample_id: codenet_503767e82e0ffadb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void initialize_segment_flags(int a, int b, int *is_prime_small, int *is_prime) {
    for (int i = 0; (long long)i * i < b; ++i) {
        is_prime_small[i] = 1;
    }
    for (int i = 0; i <= b - a; ++i) {
        is_prime[i] = 1;
    }
    for (int i = 2; (long long)i * i <= b; ++i) {
        int v = is_prime_small[i];
        is_prime_small[i] = (v > 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void initialize_segment_flags(int a, int b, int *is_prime_small, int *is_prime)
{
    int small_count = 0;
    if (b > 0) {
        long long x = (long long)b - 1;
        long long lo = 0, hi = 46340, ans = 0;
        while (lo <= hi) {
            long long mid = (lo + hi) >> 1;
            long long sq = mid * mid;
            if (sq <= x) {
                ans = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        small_count = (int)(ans + 1);
    }

    for (int i = 0; i < small_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(small_count - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)is_prime_small + i, vone, vl);
        i += (int)vl;
    }

    long long diff = (long long)b - (long long)a;
    int n = (diff >= 0) ? (int)(diff + 1) : 0;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)is_prime + i, vone, vl);
        i += (int)vl;
    }

    int sqrt_b = 1;
    if (b >= 0) {
        long long x = (long long)b;
        long long lo = 0, hi = 46340, ans = 0;
        while (lo <= hi) {
            long long mid = (lo + hi) >> 1;
            long long sq = mid * mid;
            if (sq <= x) {
                ans = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        sqrt_b = (int)ans;
    }

    if (sqrt_b >= 2) {
        int idx = 2;
        while (idx <= sqrt_b) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(sqrt_b - idx + 1));
            int32_t *dst = (int32_t *)is_prime_small + idx;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)dst, vl);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(dst, zeros, vl);
            __riscv_vse32_v_i32m1_m(m, dst, ones, vl);
            idx += (int)vl;
        }
    }
}
