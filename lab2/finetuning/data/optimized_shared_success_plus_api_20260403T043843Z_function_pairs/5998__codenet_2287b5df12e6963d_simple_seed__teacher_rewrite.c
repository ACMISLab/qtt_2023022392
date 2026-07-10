/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5998
 * Dataset record id: teacher::codenet_2287b5df12e6963d_simple_seed::whitelist_strict_v1
 * sample_id: codenet_2287b5df12e6963d_simple_seed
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
int serchPrime(const unsigned char *num, int limit, int *prime) {
    int count = 0;
    for (int i = 2; i <= limit; ++i) {
        int is_prime = (num[i] == 0);
        prime[count] = i;
        count += is_prime;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int serchPrime(const unsigned char *num, int limit, int *prime)
{
    int count = 0;
    if (limit < 2) return 0;

    for (int i = 2; i <= limit; ) {
        size_t avl = (size_t)(limit - i + 1);
        size_t vl = __riscv_vsetvl_e8mf4(avl);

        vuint8mf4_t vnum8 = __riscv_vle8_v_u8mf4(num + i, vl);
        vuint32m1_t vnum32 = __riscv_vzext_vf4_u32m1(vnum8, vl);
        vbool32_t m_is_prime = __riscv_vmseq_vx_u32m1_b32(vnum32, 0, vl);

        vuint32m1_t vids = __riscv_vid_v_u32m1(vl);
        vids = __riscv_vadd_vx_u32m1(vids, (uint32_t)i, vl);

        vuint32m1_t vprimes = __riscv_vcompress_vm_u32m1(vids, m_is_prime, vl);
        size_t ntrue = (size_t)__riscv_vcpop_m_b32(m_is_prime, vl);

        if (ntrue) {
            size_t vl_store = __riscv_vsetvl_e32m1(ntrue);
            __riscv_vse32_v_u32m1((uint32_t *)(prime + count), vprimes, vl_store);
            count += (int)ntrue;
        }

        i += (int)vl;
    }

    if (num[limit] != 0) {
        prime[count] = limit;
    }
    return count;
}
