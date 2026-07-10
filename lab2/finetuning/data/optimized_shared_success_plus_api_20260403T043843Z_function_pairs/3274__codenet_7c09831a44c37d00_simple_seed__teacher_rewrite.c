/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3274
 * Dataset record id: teacher::codenet_7c09831a44c37d00_simple_seed::grounded_direct_v1
 * sample_id: codenet_7c09831a44c37d00_simple_seed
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
void classify_prime_like(const int *input, int *output, int n) {
    for (int i = 0; i < n; ++i) {
        int raw = input[i];
        int is_prime_like = (raw == 2) || (raw > 2 && (raw % 2 != 0));
        output[i] = is_prime_like;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void classify_prime_like(const int *input, int *output, int n)
{
    const int32_t *restrict in = (const int32_t *)input;
    int32_t *restrict out = (int32_t *)output;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vraw = __riscv_vle32_v_i32m1(in + i, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vraw, 2, vl);
        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(vraw, 2, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vraw, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);

        vbool32_t m_gt2_odd = __riscv_vmand_mm_b32(m_gt2, m_odd, vl);
        vbool32_t m_prime_like = __riscv_vmor_mm_b32(m_eq2, m_gt2_odd, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, m_prime_like, vl);
        __riscv_vse32_v_i32m1(out + i, vout, vl);

        i += (int)vl;
    }
}
