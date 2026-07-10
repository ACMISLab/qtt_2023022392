/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3456
 * Dataset record id: teacher::codenet_831b59fd7897b12e_simple_seed::grounded_direct_v1
 * sample_id: codenet_831b59fd7897b12e_simple_seed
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
void mark_non_prime_simple(int *prime, int n) {
    if (n > 0) {
        prime[0] = 1;
    }
    if (n > 1) {
        prime[1] = 1;
    }
    for (int i = 2; i < n; ++i) {
        prime[i] = (i > 2) && ((i & 1) == 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_prime_simple(int *prime, int n)
{
    if (n <= 0) {
        return;
    }
    prime[0] = 1;
    if (n <= 1) {
        return;
    }
    prime[1] = 1;
    if (n <= 2) {
        return;
    }

    prime[2] = 0;

    int i = 3;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(n - i));
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t parity = __riscv_vand_vx_u32m1(vind, 1u, vl);
        vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(parity, 0u, vl);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, meven, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prime + i), vout, vl);

        i += (int)vl;
    }
}
