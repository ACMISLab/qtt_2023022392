/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6022
 * Dataset record id: teacher::codenet_3155ce9384c69baf_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3155ce9384c69baf_simple_seed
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
void simple_mark_multiples(int *pl, int m, int i) {
    for (int j = i + 1; j < m; ++j) {
        pl[j] = (j % i == 0) ? 0 : pl[j];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_mark_multiples(int *pl, int m, int i)
{
    for (int j = i + 1; j < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));

        vint32m1_t vpl = __riscv_vle32_v_i32m1((const int32_t *)(pl + j), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
        vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vj, (uint32_t)i, vl);
        vbool32_t m_zero = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vpl, vzero, m_zero, vl);
        __riscv_vse32_v_i32m1((int32_t *)(pl + j), vout, vl);

        j += (int)vl;
    }
}
