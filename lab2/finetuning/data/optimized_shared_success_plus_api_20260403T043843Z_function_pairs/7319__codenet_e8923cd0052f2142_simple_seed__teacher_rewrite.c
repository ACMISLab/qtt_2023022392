/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7319
 * Dataset record id: teacher::codenet_e8923cd0052f2142_simple_seed::grounded_direct_v1
 * sample_id: codenet_e8923cd0052f2142_simple_seed
 * split: test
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
void seed_prime_parity_filter(const int *input, int *mask, int n) {
    for (int i = 0; i < n; ++i) {
        int x = input[i];
        mask[i] = (x == 2) || ((x > 2) && ((x & 1) != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_prime_parity_filter(const int *input, int *mask, int n)
{
    if (n <= 0) return;

    const int32_t *in32 = (const int32_t *)(const void *)input;
    int32_t *mask32 = (int32_t *)(void *)mask;

    int i = 0;
    while (i < n) {
        size_t remaining = (size_t)(n - i);
        size_t avl = remaining;
        if (avl > (size_t)256) avl = (size_t)256;
        size_t vl = __riscv_vsetvl_e32m1(avl);

        vint32m1_t vx = __riscv_vle32_v_i32m1(in32 + i, vl);
        vbool32_t meq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t mgt2 = __riscv_vmsgt_vx_i32m1_b32(vx, 2, vl);
        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t modd_gt2 = __riscv_vmand_mm_b32(mgt2, modd, vl);
        vbool32_t mres = __riscv_vmor_mm_b32(meq2, modd_gt2, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(mask32 + i, vzero, vl);
        __riscv_vse32_v_i32m1_m(mres, mask32 + i, vone, vl);

        i += (int)vl;
    }
}
