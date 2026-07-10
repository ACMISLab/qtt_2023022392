/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2293
 * Dataset record id: teacher::codenet_52f506e9eca64809_simple_seed::grounded_direct_v1
 * sample_id: codenet_52f506e9eca64809_simple_seed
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
int collect_primes_from_flags(const int *isPrime, int maxPrime, int *prime) {
    int p = 0;
    for (int i = 2; i <= maxPrime; ++i) {
        int keep = isPrime[i] != 0;
        prime[p] = i;
        p += keep;
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_primes_from_flags(const int *isPrime, int maxPrime, int *prime)
{
    int p = 0;
    int i = 2;
    while (i <= maxPrime) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(maxPrime - i + 1));

        vint32m1_t vflags = __riscv_vle32_v_i32m1(isPrime + i, vl);
        vbool32_t m_keep = __riscv_vmsne_vx_i32m1_b32(vflags, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (unsigned int)i, vl);
        vuint32m1_t vpacked = __riscv_vcompress_vm_u32m1(vind, m_keep, vl);

        unsigned long cnt = __riscv_vcpop_m_b32(m_keep, vl);
        if (cnt) {
            __riscv_vse32_v_u32m1((unsigned int *)(prime + p), vpacked, cnt);
            p += (int)cnt;
        }

        i += (int)vl;
    }

    if (maxPrime >= 2 && isPrime[maxPrime] == 0) {
        prime[p] = maxPrime;
    }
    return p;
}
