/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1532
 * Dataset record id: teacher::codenet_3694e1b73625cd8e_simple_seed::grounded_direct_v1
 * sample_id: codenet_3694e1b73625cd8e_simple_seed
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
_Bool isallzero(const int *restrict n, int m, int num) {
    int ok = 1;
    for (int i = 0; i < num; ++i) {
        int is_target = (i == m);
        int is_zero = (n[i] == 0);
        ok &= (is_target | is_zero);
    }
    return ok != 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool isallzero(const int *restrict n, int m, int num)
{
    if (num <= 0) return 1;

    if ((unsigned)m < (unsigned)num) {
        for (int i = 0; i < m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(n + i), vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            if (__riscv_vfirst_m_b32(nz, vl) >= 0) return 0;
            i += (int)vl;
        }
        for (int i = m + 1; i < num; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(num - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(n + i), vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            if (__riscv_vfirst_m_b32(nz, vl) >= 0) return 0;
            i += (int)vl;
        }
        return 1;
    }

    for (int i = 0; i < num; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(num - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(n + i), vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        if (__riscv_vfirst_m_b32(nz, vl) >= 0) return 0;
        i += (int)vl;
    }
    return 1;
}
