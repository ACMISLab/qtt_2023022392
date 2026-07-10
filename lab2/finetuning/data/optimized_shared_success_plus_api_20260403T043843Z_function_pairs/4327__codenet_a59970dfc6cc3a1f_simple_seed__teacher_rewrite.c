/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4327
 * Dataset record id: teacher::codenet_a59970dfc6cc3a1f_simple_seed::grounded_direct_v1
 * sample_id: codenet_a59970dfc6cc3a1f_simple_seed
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
void simple_prime_flags(const int *input, int *output, int len) {
    for (int i = 0; i < len; ++i) {
        int n = input[i];
        int is_prime = (n >= 2);
        if (n == 2 || n == 3) {
            is_prime = 1;
        }
        if (n > 3 && (n % 2 == 0)) {
            is_prime = 0;
        }
        for (int d = 3; d < n; d += 2) {
            if (n % d == 0) {
                is_prime = 0;
            }
        }
        output[i] = is_prime;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_prime_flags(const int *input, int *output, int len)
{
    if (len <= 0) {
        return;
    }

    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));

        int max_n = 0;
        for (size_t t = 0; t < vl; ++t) {
            int v = input[i + (int)t];
            if (v > max_n) {
                max_n = v;
            }
        }

        int max_sqrt = 1;
        if (max_n > 0) {
            int r = (int)__builtin_sqrt((double)max_n);
            while ((long long)(r + 1) * (long long)(r + 1) <= (long long)max_n) {
                ++r;
            }
            while ((long long)r * (long long)r > (long long)max_n) {
                --r;
            }
            max_sqrt = r;
        }

        vint32m1_t vn = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);

        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vn, 2, vl);
        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vn, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vn, 2, vl);
        vbool32_t m_even_gt2 = __riscv_vmand_mm_b32(m_even, m_gt2, vl);
        vbool32_t m_prime =
            __riscv_vmand_mm_b32(m_ge2, __riscv_vmnot_m_b32(m_even_gt2, vl), vl);

        for (int d = 3; d <= max_sqrt; d += 2) {
            int dd = d * d;
            vbool32_t m_need =
                __riscv_vmand_mm_b32(m_prime, __riscv_vmsge_vx_i32m1_b32(vn, dd, vl), vl);
            vint32m1_t rem = __riscv_vrem_vx_i32m1(vn, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            vbool32_t m_factor = __riscv_vmand_mm_b32(m_need, m_div0, vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_factor, vl), vl);
        }

        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(zeros, 1, m_prime, vl);
        __riscv_vse32_v_i32m1((int32_t *)(output + i), vout, vl);

        i += (int)vl;
    }
}
