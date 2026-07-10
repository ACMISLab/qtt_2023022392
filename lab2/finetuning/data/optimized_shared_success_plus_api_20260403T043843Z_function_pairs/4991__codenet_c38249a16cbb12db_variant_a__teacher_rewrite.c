/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4991
 * Dataset record id: teacher::codenet_c38249a16cbb12db_variant_a::grounded_direct_v1
 * sample_id: codenet_c38249a16cbb12db_variant_a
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
int extract_stride_primes(const int *values, int n, int stride, int *out_primes, int out_cap, long long *sum_primes) {
    int count = 0;
    long long sum = 0;

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n && count < out_cap; i += stride) {
        int x = values[i];
        if (x < 2) {
            continue;
        }

        int is_prime = 1;
        if ((x & 1) == 0) {
            is_prime = (x == 2);
        } else {
            for (int d = 3; (long long)d * d <= (long long)x; d += 2) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        if (is_prime) {
            out_primes[count] = x;
            sum += x;
            ++count;
        }
    }

    if (sum_primes != 0) {
        *sum_primes = sum;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_stride_primes(const int *values, int n, int stride, int *out_primes, int out_cap, long long *sum_primes)
{
    int count = 0;
    long long sum = 0;

    if (stride <= 0) {
        stride = 1;
    }

    if (n > 0 && out_cap > 0) {
        int i = 0;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        while (i < n && count < out_cap) {
            int remaining = n - i;
            int lanes_left = (remaining + stride - 1) / stride;
            size_t vl = __riscv_vsetvl_e32m1((size_t)lanes_left);

            vint32m1_t vx = __riscv_vlse32_v_i32m1(values + i, byte_stride, vl);

            vbool32_t mask_x_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
            vbool32_t mask_ge2 = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);
            vint32m1_t vx_and1 = __riscv_vand_vx_i32m1(vx, 1, vl);
            vbool32_t mask_odd = __riscv_vmsne_vx_i32m1_b32(vx_and1, 0, vl);

            vbool32_t mask_prime_odd = __riscv_vmand_mm_b32(mask_ge2, mask_odd, vl);
            vbool32_t mask_need = mask_prime_odd;

            for (int d = 3; d <= 46340; d += 2) {
                int dd = d * d;
                vbool32_t mask_range = __riscv_vmsge_vx_i32m1_b32(vx, dd, vl);
                mask_range = __riscv_vmand_mm_b32(mask_range, mask_need, vl);
                if (__riscv_vcpop_m_b32(mask_range, vl) == 0) {
                    break;
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
                vbool32_t mask_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                mask_div = __riscv_vmand_mm_b32(mask_div, mask_range, vl);

                vbool32_t mask_not_div = __riscv_vmnot_m_b32(mask_div, vl);
                mask_prime_odd = __riscv_vmand_mm_b32(mask_prime_odd, mask_not_div, vl);
                mask_need = __riscv_vmand_mm_b32(mask_range, mask_not_div, vl);
            }

            vbool32_t mask_prime = __riscv_vmor_mm_b32(mask_x_eq2, mask_prime_odd, vl);
            size_t k = __riscv_vcpop_m_b32(mask_prime, vl);
            if (k != 0) {
                vint32m1_t vprimes = __riscv_vcompress_vm_i32m1(vx, mask_prime, vl);
                size_t space = (size_t)(out_cap - count);
                size_t r = (k < space) ? k : space;
                __riscv_vse32_v_i32m1(out_primes + count, vprimes, r);
                count += (int)r;
            }

            i += (int)vl * stride;
        }
    }

    if (sum_primes != 0) {
        for (int j = 0; j < count; ++j) {
            sum += (long long)out_primes[j];
        }
        *sum_primes = sum;
    }
    return count;
}
