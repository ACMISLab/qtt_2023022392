/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2652
 * Dataset record id: teacher::codenet_6106ca2919d92be6_simple_seed::grounded_direct_v1
 * sample_id: codenet_6106ca2919d92be6_simple_seed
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
int collect_primes(const int *prime, int n, int *primes_out) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (prime[i] != 0) {
            primes_out[count] = i;
            ++count;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_primes(const int *prime, int n, int *primes_out)
{
    int count = 0;
    int i = 0;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(prime + i, vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

        size_t found = __riscv_vcpop_m_b32(nz, vl);
        if (found) {
            vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
            idx = __riscv_vadd_vx_u32m1(idx, (unsigned)i, vl);
            vuint32m1_t packed = __riscv_vcompress_vm_u32m1(idx, nz, vl);
            size_t vl_out = __riscv_vsetvl_e32m1(found);
            __riscv_vse32_v_u32m1((unsigned *)primes_out + count, packed, vl_out);
            count += (int)found;
        }

        i += (int)vl;
    }

    return count;
}
