/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5466
 * Dataset record id: teacher::codenet_d96794e36288d41c_simple_seed::grounded_direct_v1
 * sample_id: codenet_d96794e36288d41c_simple_seed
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
int makeprime(int *prime, int capacity) {
    int length = 0;
    if (capacity <= 0) return 0;

    prime[length++] = 2;
    for (int i = 3; i < 1000000 && length < capacity; i += 2) {
        int is_prime = 1;
        for (int j = 0; j < length; ++j) {
            if (i % prime[j] == 0) {
                is_prime = 0;
                break;
            }
            if (prime[j] > i / prime[j]) {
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
int makeprime(int *prime, int capacity)
{
    int length = 0;
    if (capacity <= 0) {
        return 0;
    }

    prime[length++] = 2;

    for (int i = 3; i < 1000000 && length < capacity; i += 2) {
        int is_prime = 1;
        int j = 0;

        while (j < length) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(length - j));
            vint32m1_t vpr = __riscv_vle32_v_i32m1((const int32_t *)(prime + j), vl);

            vint32m1_t vi = __riscv_vmv_v_x_i32m1(i, vl);
            vint32m1_t vrem = __riscv_vrem_vv_i32m1(vi, vpr, vl);
            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            if (__riscv_vfirst_m_b32(m_div, vl) >= 0) {
                is_prime = 0;
                break;
            }

            vint32m1_t vsq = __riscv_vmul_vv_i32m1(vpr, vpr, vl);
            vbool32_t m_stop = __riscv_vmsgt_vx_i32m1_b32(vsq, i, vl);
            if (__riscv_vfirst_m_b32(m_stop, vl) >= 0) {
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
