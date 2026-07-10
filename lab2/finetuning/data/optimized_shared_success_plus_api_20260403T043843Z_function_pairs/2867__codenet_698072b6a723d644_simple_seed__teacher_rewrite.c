/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2867
 * Dataset record id: teacher::codenet_698072b6a723d644_simple_seed::grounded_direct_v1
 * sample_id: codenet_698072b6a723d644_simple_seed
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
int sieve(int n, int *is_prime){
    int count = 0;
    for (int i = 0; i <= n; ++i) {
        int ge2 = i >= 2;
        int is2 = i == 2;
        int odd = i & 1;
        int v = ge2 & (odd | is2);
        is_prime[i] = v;
        count += v;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve(int n, int *is_prime)
{
    int count = 0;
    if (n < 0) {
        return 0;
    }
    if (n >= 0) is_prime[0] = 0;
    if (n >= 1) is_prime[1] = 0;
    if (n >= 2) {
        is_prime[2] = 1;
        count = 1;
    }
    if (n < 3) {
        return count;
    }

    const size_t len = (size_t)(n - 2);
    const size_t vlmax = __riscv_vsetvl_e32m1(len);
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (int i = 3; i <= n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t v = __riscv_vand_vx_u32m1(vid, 1u, vl);
        if (i & 1) {
            v = __riscv_vxor_vx_u32m1(v, 1u, vl);
        }

        __riscv_vse32_v_u32m1((uint32_t *)(is_prime + i), v, vl);
        vacc = __riscv_vadd_vv_u32m1_tu(vacc, vacc, v, vl);
        i += (int)vl;
    }

    const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);
    const vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    uint32_t reduced = 0;
    __riscv_vse32_v_u32m1(&reduced, red, 1);
    return count + (int)reduced;
}
