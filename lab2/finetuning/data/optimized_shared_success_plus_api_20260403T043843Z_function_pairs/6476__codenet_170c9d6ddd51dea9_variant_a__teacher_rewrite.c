/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6476
 * Dataset record id: teacher::codenet_170c9d6ddd51dea9_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_170c9d6ddd51dea9_variant_a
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
int reduce_primes_strided(const int *arr, int length, int stride, int *prime_sum) {
    if (prime_sum) {
        *prime_sum = 0;
    }
    if (!arr || length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int count = 0;
    int sum = 0;

    for (int i = 0; i < length; i += stride) {
        int x = arr[i];
        int is_prime = 1;

        if (x < 2) {
            is_prime = 0;
        } else if (x != 2 && (x % 2 == 0)) {
            is_prime = 0;
        } else {
            for (int d = 3; d <= x / d; d += 2) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        if (is_prime) {
            count += 1;
            sum += x;
        } else if (x > 1) {
            sum -= (x & 1);
        }
    }

    if (prime_sum) {
        *prime_sum = sum;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_primes_strided(const int *arr, int length, int stride, int *prime_sum)
{
    if (prime_sum) {
        *prime_sum = 0;
    }
    if (!arr || length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    const int count_elems = (int)(((long long)length + (long long)stride - 1LL) / (long long)stride);
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count_elems);
    vint32m1_t vsum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int processed = 0; processed < count_elems; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count_elems - processed));
        const vint32m1_t vx =
            __riscv_vlse32_v_i32m1((const int32_t *)(const void *)(arr + processed * stride), byte_stride, vl);

        vbool32_t m_prime = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);

        const vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vx, 2, vl);
        const vint32m1_t vand1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        const vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
        const vbool32_t m_even_gt2 = __riscv_vmand_mm_b32(m_gt2, m_even, vl);
        m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_even_gt2, vl), vl);

        vbool32_t m_loop =
            __riscv_vmand_mm_b32(m_prime, __riscv_vmsgt_vx_i32m1_b32(vx, 3, vl), vl);
        for (int d = 3;; d += 2) {
            const int dd = d * d;
            const vbool32_t m_need =
                __riscv_vmand_mm_b32(m_loop, __riscv_vmsge_vx_i32m1_b32(vx, dd, vl), vl);
            if (__riscv_vfirst_m_b32(m_need, vl) < 0) {
                break;
            }

            const vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            const vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            const vbool32_t m_comp = __riscv_vmand_mm_b32(m_need, m_div0, vl);

            const vbool32_t m_keep = __riscv_vmnot_m_b32(m_comp, vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, m_keep, vl);
            m_loop = __riscv_vmand_mm_b32(m_loop, m_keep, vl);
        }

        vsum_acc = __riscv_vadd_vv_i32m1_m(m_prime, vsum_acc, vx, vl);
        vcnt_acc = __riscv_vadd_vx_i32m1_m(m_prime, vcnt_acc, 1, vl);

        const vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        const vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);
        const vbool32_t m_comp_odd =
            __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_prime, vl), __riscv_vmand_mm_b32(m_gt1, m_odd, vl), vl);
        vsum_acc = __riscv_vadd_vx_i32m1_m(m_comp_odd, vsum_acc, -1, vl);

        processed += (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const int sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vsum_acc, vzero, vlmax));
    const int count = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, vzero, vlmax));

    if (prime_sum) {
        *prime_sum = sum;
    }
    return count;
}
