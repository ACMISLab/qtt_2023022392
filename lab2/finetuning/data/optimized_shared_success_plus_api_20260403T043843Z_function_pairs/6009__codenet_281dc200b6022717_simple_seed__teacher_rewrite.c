/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6009
 * Dataset record id: teacher::codenet_281dc200b6022717_simple_seed::whitelist_strict_v1
 * sample_id: codenet_281dc200b6022717_simple_seed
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
void isPrime(const int *input, int *output, int n) {
    for (int i = 0; i < n; ++i) {
        int x = input[i];
        output[i] = (x > 1) && ((x == 2) || (x % 2 != 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void isPrime(const int *input, int *output, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);

        const vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        const vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);

        const vint32m1_t vlsb = __riscv_vand_vx_i32m1(vx, 1, vl);
        const vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);

        const vbool32_t m_sel = __riscv_vmand_mm_b32(m_gt1, __riscv_vmor_mm_b32(m_eq2, m_odd, vl), vl);
        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, 1, m_sel, vl);
        __riscv_vse32_v_i32m1((int32_t *)(output + i), vout, vl);

        i += (int)vl;
    }
}
