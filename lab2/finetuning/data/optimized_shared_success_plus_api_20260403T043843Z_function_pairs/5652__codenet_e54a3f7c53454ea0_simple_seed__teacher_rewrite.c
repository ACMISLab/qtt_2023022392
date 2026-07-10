/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5652
 * Dataset record id: teacher::codenet_e54a3f7c53454ea0_simple_seed::grounded_direct_v1
 * sample_id: codenet_e54a3f7c53454ea0_simple_seed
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
int is_prime_simple(int n, const int *primes, int primescnt) {
    if (n < 2) return 0;
    int flg = 0;
    for (int j = 0; j < primescnt; ++j) {
        int p = primes[j];
        if ((long long)p * p > n) break;
        if (n % p == 0) {
            flg = 1;
            break;
        }
    }
    return !flg;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_simple(int n, const int *primes, int primescnt)
{
    if (n < 2) return 0;

    int j = 0;
    while (j < primescnt) {
        int p0 = primes[j];
        if ((long long)p0 * (long long)p0 > (long long)n) {
            break;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)(primescnt - j));
        while (vl > 1) {
            int plast = primes[j + (int)vl - 1];
            if ((long long)plast * (long long)plast <= (long long)n) {
                break;
            }
            vl -= 1;
        }

        vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(primes + j), vl);
        vint32m1_t vn = __riscv_vmv_v_x_i32m1((int32_t)n, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vn, vp, vl);
        vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        long first = __riscv_vfirst_m_b32(mdiv, vl);
        if (first >= 0) {
            return 0;
        }

        j += (int)vl;
    }

    return 1;
}
