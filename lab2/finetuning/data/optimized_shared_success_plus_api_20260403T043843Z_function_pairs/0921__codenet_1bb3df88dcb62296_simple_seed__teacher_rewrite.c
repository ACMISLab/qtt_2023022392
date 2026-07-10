/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0921
 * Dataset record id: teacher::codenet_1bb3df88dcb62296_simple_seed::grounded_direct_v1
 * sample_id: codenet_1bb3df88dcb62296_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int find_row_run_ge3_value(const int t[restrict static 5][5], int i) {
    int n = 0;
    for (int j = 0; j < 5; ++j) {
        int v = t[i][j];
        int cnt = 0;
        int active = (v != 0);
        for (int k = j; k < 5; ++k) {
            int same = active && (v == t[i][k]);
            cnt += same;
            active = same;
        }
        if (cnt >= 3) {
            n = v;
        }
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_row_run_ge3_value(const int t[restrict static 5][5], int i)
{
    const int32_t *rowp = (const int32_t *)(const void *)&t[i][0];
    const size_t vl = __riscv_vsetvl_e32m1(5);

    const vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
    const vint32m1_t v1 = __riscv_vslidedown_vx_i32m1(v, 1, vl);
    const vint32m1_t v2 = __riscv_vslidedown_vx_i32m1(v, 2, vl);

    const vbool32_t m_eq1 = __riscv_vmseq_vv_i32m1_b32(v, v1, vl);
    const vbool32_t m_eq2 = __riscv_vmseq_vv_i32m1_b32(v, v2, vl);
    const vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

    vbool32_t m = __riscv_vmand_mm_b32(m_eq1, m_eq2, vl);
    m = __riscv_vmand_mm_b32(m, m_nz, vl);

    long idx = __riscv_vfirst_m_b32(m, vl);
    if (idx < 0) {
        return 0;
    }

    vint32m1_t vs = __riscv_vslidedown_vx_i32m1(v, (size_t)idx, vl);
    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, vs, 1);
    return (int)out;
}
