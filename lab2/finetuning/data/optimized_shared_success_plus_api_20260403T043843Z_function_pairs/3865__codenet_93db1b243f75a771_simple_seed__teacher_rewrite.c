/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3865
 * Dataset record id: teacher::codenet_93db1b243f75a771_simple_seed::grounded_direct_v1
 * sample_id: codenet_93db1b243f75a771_simple_seed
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
int collect_primes(int n, const int *is_prime, int *prime) {
    int p = 0;
    for (int i = 2; i <= n; ++i) {
        int keep = is_prime[i] != 0;
        prime[p] = i;
        p += keep;
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_primes(int n, const int *is_prime, int *prime)
{
    int p = 0;
    if (n < 2) {
        return 0;
    }

    const int32_t *flags = (const int32_t *)is_prime;
    int i = 2;

    while (i <= n) {
        size_t remaining = (size_t)(n - i + 1);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t vflags = __riscv_vle32_v_i32m1(flags + i, vl);
        vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(vflags, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vnums_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t vnums = __riscv_vreinterpret_v_u32m1_i32m1(vnums_u);

        vint32m1_t vcomp = __riscv_vcompress_vm_i32m1(vnums, keep, vl);
        size_t count = __riscv_vcpop_m_b32(keep, vl);

        if (count) {
            size_t vl_out = __riscv_vsetvl_e32m1(count);
            __riscv_vse32_v_i32m1((int32_t *)(prime + p), vcomp, vl_out);
            p += (int)count;
        }

        i += (int)vl;
    }

    return p;
}
