/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6302
 * Dataset record id: teacher::codenet_1f798448ced87096_simple_seed::skeleton_first_v1
 * sample_id: codenet_1f798448ced87096_simple_seed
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
void mark_prime_basic(const int *nums, int *is_prime, int n) {
    for (int i = 0; i < n; ++i) {
        int x = nums[i];
        int ge2 = x >= 2;
        int is2 = x == 2;
        int odd = (x % 2) != 0;
        is_prime[i] = ge2 & (is2 | odd);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_basic(const int *nums, int *is_prime, int n)
{
    const int32_t *in = (const int32_t *)nums;
    int32_t *out = (int32_t *)is_prime;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1(in + i, vl);

        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_is2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);

        vint32m1_t vodd = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);

        vbool32_t m_is2_or_odd = __riscv_vmor_mm_b32(m_is2, m_odd, vl);
        vbool32_t m_prime = __riscv_vmand_mm_b32(m_ge2, m_is2_or_odd, vl);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, 1, m_prime, vl);
        __riscv_vse32_v_i32m1(out + i, vout, vl);

        i += (int)vl;
    }
}
