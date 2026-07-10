/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5930
 * Dataset record id: teacher::codenet_fd5ccc5c6582b846_simple_seed::grounded_direct_v1
 * sample_id: codenet_fd5ccc5c6582b846_simple_seed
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
int update_primes_simple(int *restrict primes, int max_num, int top_prime)
{
    int has_next = 1;

    while (has_next && top_prime > 0 && top_prime <= max_num / 2) {
        for (int count = top_prime * 2; count <= max_num; count += top_prime) {
            primes[count] = 0;
        }

        int next_prime = top_prime;
        has_next = 0;
        for (int i = top_prime + 1; i <= max_num; ++i) {
            int take = (!has_next) && (primes[i] != 0);
            next_prime = take ? i : next_prime;
            has_next = has_next || take;
        }

        top_prime = next_prime;
    }

    return top_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_primes_simple(int *restrict primes, int max_num, int top_prime)
{
    int has_next = 1;

    while (has_next && top_prime > 0 && top_prime <= max_num / 2) {
        int32_t *p = (int32_t *)primes;
        int step = top_prime;

        int idx = top_prime * 2;
        if (idx <= max_num) {
            const ptrdiff_t stride_bytes = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
            while (idx <= max_num) {
                int remaining = (max_num - idx) / step + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(p + idx, stride_bytes, vz, vl);
                idx += (int)(vl * (size_t)step);
            }
        }

        int next_prime = top_prime;
        has_next = 0;

        int i = top_prime + 1;
        while (i <= max_num) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_num - i + 1));
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                next_prime = i + (int)first;
                has_next = 1;
                break;
            }
            i += (int)vl;
        }

        top_prime = next_prime;
    }

    return top_prime;
}
