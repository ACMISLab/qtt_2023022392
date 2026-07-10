/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6873
 * Dataset record id: teacher::codenet_6e7b4e57b312b1ef_simple_seed::grounded_direct_v1
 * sample_id: codenet_6e7b4e57b312b1ef_simple_seed
 * split: val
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
int sieve_collect_odd_primes(int max_n, unsigned char *flag, int *prime, int ptr) {
    for (int i = 3; i <= max_n; i += 2) {
        if (!flag[i]) {
            prime[ptr++] = i;
            for (int j = 2 * i; j <= max_n; j += i) {
                flag[j] = 1;
            }
        }
    }
    return ptr;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_collect_odd_primes(int max_n, unsigned char *flag, int *prime, int ptr)
{
    for (int i = 3; i <= max_n; i += 2) {
        if (!flag[i]) {
            prime[ptr++] = i;

            if (i <= (max_n >> 1)) {
                uint32_t j = (uint32_t)i + (uint32_t)i;
                uint32_t remain = (uint32_t)(max_n - (int)j) / (uint32_t)i + 1u;

                while (remain) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)remain);
                    vuint32m4_t k = __riscv_vid_v_u32m4(vl);
                    vuint32m4_t idx = __riscv_vmul_vx_u32m4(k, (uint32_t)i, vl);
                    idx = __riscv_vadd_vx_u32m4(idx, j, vl);

                    __riscv_vsuxei32_v_u8m1(flag, idx, __riscv_vmv_v_x_u8m1((uint8_t)1, vl), vl);

                    remain -= (uint32_t)vl;
                    j += (uint32_t)i * (uint32_t)vl;
                }
            }
        }
    }

    return ptr;
}
