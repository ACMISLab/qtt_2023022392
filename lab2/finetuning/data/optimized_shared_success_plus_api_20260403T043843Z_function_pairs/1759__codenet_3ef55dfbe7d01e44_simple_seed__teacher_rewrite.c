/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1759
 * Dataset record id: teacher::codenet_3ef55dfbe7d01e44_simple_seed::grounded_direct_v1
 * sample_id: codenet_3ef55dfbe7d01e44_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int clear_triplet_cols(int a[5][10]) {
    int ret = 0;
    for (int j = 0; j < 10; ++j) {
        int v = a[0][j];
        if (v != 0 && v == a[1][j] && v == a[2][j]) {
            a[0][j] = 0;
            a[1][j] = 0;
            a[2][j] = 0;
            ret = 1;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_triplet_cols(int a[5][10])
{
    int32_t *row0 = (int32_t *)a[0];
    int32_t *row1 = (int32_t *)a[1];
    int32_t *row2 = (int32_t *)a[2];

    size_t vl = __riscv_vsetvl_e32m4(10);

    vint32m4_t v0 = __riscv_vle32_v_i32m4(row0, vl);
    vint32m4_t v1 = __riscv_vle32_v_i32m4(row1, vl);
    vint32m4_t v2 = __riscv_vle32_v_i32m4(row2, vl);

    vbool8_t m_eq01 = __riscv_vmseq_vv_i32m4_b8(v0, v1, vl);
    vbool8_t m_eq02 = __riscv_vmseq_vv_i32m4_b8(v0, v2, vl);
    vbool8_t m_nz = __riscv_vmsne_vx_i32m4_b8(v0, 0, vl);

    vbool8_t mask = __riscv_vmand_mm_b8(m_eq01, m_eq02, vl);
    mask = __riscv_vmand_mm_b8(mask, m_nz, vl);

    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
    __riscv_vse32_v_i32m4_m(mask, row0, vzero, vl);
    __riscv_vse32_v_i32m4_m(mask, row1, vzero, vl);
    __riscv_vse32_v_i32m4_m(mask, row2, vzero, vl);

    return __riscv_vcpop_m_b8(mask, vl) ? 1 : 0;
}
