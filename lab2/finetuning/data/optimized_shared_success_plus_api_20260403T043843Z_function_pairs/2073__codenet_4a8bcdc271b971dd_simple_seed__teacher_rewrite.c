/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2073
 * Dataset record id: teacher::codenet_4a8bcdc271b971dd_simple_seed::grounded_direct_v1
 * sample_id: codenet_4a8bcdc271b971dd_simple_seed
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
int collect_primes_from_flags(const int *is_prime, int n, int *prime) {
    int p = 0;
    for (int i = n + 1; i <= 2 * n; ++i) {
        int keep = is_prime[i] != 0;
        if (keep) {
            prime[p] = i;
            p += 1;
        }
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_primes_from_flags(const int *is_prime, int n, int *prime)
{
    int p = 0;
    int end = 2 * n;
    const int32_t *flags = (const int32_t *)is_prime;

    for (int i = n + 1; i <= end; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i + 1));
        vint32m1_t vflags = __riscv_vle32_v_i32m1(flags + i, vl);
        vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(vflags, 0, vl);

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vvals = __riscv_vadd_vx_u32m1(vidx, (uint32_t)i, vl);
        vuint32m1_t vpack = __riscv_vcompress_vm_u32m1(vvals, keep, vl);

        size_t cnt = __riscv_vcpop_m_b32(keep, vl);
        __riscv_vse32_v_u32m1((uint32_t *)prime + p, vpack, cnt);
        p += (int)cnt;

        i += (int)vl;
    }

    return p;
}
