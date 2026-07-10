/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1885
 * Dataset record id: teacher::codenet_439081d89db845a5_simple_seed::grounded_direct_v1
 * sample_id: codenet_439081d89db845a5_simple_seed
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
int prime_count_mismatch(const int *restrict prime, int prime_len, int a, int n) {
    int counta = 0;
    int primeCounta = 0;

    while (primeCounta < prime_len && prime[primeCounta] < a) {
        ++primeCounta;
    }

    if (primeCounta < prime_len && prime[primeCounta] == a) {
        ++counta;
        ++primeCounta;
    }

    return counta != n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_count_mismatch(const int *restrict prime, int prime_len, int a, int n)
{
    int primeCounta = 0;

    while (primeCounta < prime_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(prime_len - primeCounta));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(prime + primeCounta), vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, (int32_t)a, vl);
        long first = __riscv_vfirst_m_b32(m_ge, vl);
        if (first < 0) {
            primeCounta += (int)vl;
            continue;
        }

        primeCounta += (int)first;
        int counta = 0;
        if (primeCounta < prime_len && prime[primeCounta] == a) {
            counta = 1;
        }
        return counta != n;
    }

    return 0 != n;
}
