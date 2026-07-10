/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5776
 * Dataset record id: teacher::codenet_efaf6bf85d8517c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_efaf6bf85d8517c0_simple_seed
 * split: train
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
int has_no_nonzero_run3(const int *restrict row) {
    int end = 1;
    int j = 0;
    while (j < 5) {
        int v = row[j];
        if (v != 0) {
            int k = j;
            while (k < 5 && row[k] == v) {
                ++k;
            }
            if (k - j >= 3) {
                end = 0;
            }
        }
        ++j;
    }
    return end;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_no_nonzero_run3(const int *restrict row)
{
    const size_t vl = __riscv_vsetvl_e32m1(3);

    const vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)row, vl);
    const vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row + 1), vl);
    const vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row + 2), vl);

    const vbool32_t m_eq01 = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);
    const vbool32_t m_eq02 = __riscv_vmseq_vv_i32m1_b32(v0, v2, vl);
    const vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v0, 0, vl);

    const vbool32_t m_run = __riscv_vmand_mm_b32(m_nz, __riscv_vmand_mm_b32(m_eq01, m_eq02, vl), vl);
    return (__riscv_vcpop_m_b32(m_run, vl) != 0) ? 0 : 1;
}
