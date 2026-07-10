/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6175
 * Dataset record id: teacher::codenet_9ec0b036cf717d31_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9ec0b036cf717d31_simple_seed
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
int collect_alive_primes(const unsigned char *alive, int n, int *prime) {
    int count = 0;
    for (int i = 2; i <= n; ++i) {
        if (alive[i] != 0) {
            prime[count] = i;
            ++count;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_alive_primes(const unsigned char *alive, int n, int *prime)
{
    int count = 0;
    int i = 2;

    while (i <= n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i + 1));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(alive + i), vl);
        vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, 0, vl);

        while (1) {
            long pos = __riscv_vfirst_m_b8(m, vl);
            if (pos < 0) break;
            prime[count++] = i + (int)pos;
            vbool8_t first = __riscv_vmsof_m_b8(m, vl);
            m = __riscv_vmxor_mm_b8(m, first, vl);
        }

        i += (int)vl;
    }

    return count;
}
