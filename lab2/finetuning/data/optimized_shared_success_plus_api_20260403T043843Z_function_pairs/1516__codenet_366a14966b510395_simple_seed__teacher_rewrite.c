/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1516
 * Dataset record id: teacher::codenet_366a14966b510395_simple_seed::grounded_direct_v1
 * sample_id: codenet_366a14966b510395_simple_seed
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
int makeprime(int *prime, int max_len) {
    int length = 0;
    if (max_len <= 0) return 0;

    prime[length++] = 2;
    for (int i = 3; i < 1000000 && length < max_len; i += 2) {
        int is_prime = 1;
        for (int j = 0; j < length; ++j) {
            int p = prime[j];
            if ((long long)p * p > i) break;
            if (i % p == 0) {
                is_prime = 0;
                break;
            }
        }
        if (is_prime) {
            prime[length++] = i;
        }
    }

    return length;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int makeprime(int *prime, int max_len)
{
    int length = 0;
    if (max_len <= 0) {
        return 0;
    }

    prime[0] = 2;
    length = 1;

    for (int i = 3; i < 1000000 && length < max_len; i += 2) {
        int is_prime = 1;

        int j = 0;
        while (j < length) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(length - j));
            const vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(prime + j), vl);

            const vint32m1_t vpp = __riscv_vmul_vv_i32m1(vp, vp, vl);
            const vbool32_t mactive = __riscv_vmsle_vx_i32m1_b32(vpp, (int32_t)i, vl);
            const size_t active_count = __riscv_vcpop_m_b32(mactive, vl);
            if (active_count == 0) {
                break;
            }

            const vint32m1_t vi = __riscv_vmv_v_x_i32m1((int32_t)i, vl);
            const vint32m1_t vrem = __riscv_vrem_vv_i32m1(vi, vp, vl);
            const vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            const vbool32_t mdiv_active = __riscv_vmand_mm_b32(mdiv, mactive, vl);

            if (__riscv_vcpop_m_b32(mdiv_active, vl) != 0) {
                is_prime = 0;
                break;
            }

            if (active_count < vl) {
                break;
            }

            j += (int)vl;
        }

        if (is_prime) {
            prime[length++] = i;
        }
    }

    return length;
}
