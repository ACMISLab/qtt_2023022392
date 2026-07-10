/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5994
 * Dataset record id: teacher::codenet_204c842a097816d1_simple_seed::whitelist_strict_v1
 * sample_id: codenet_204c842a097816d1_simple_seed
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
int check(int n, int ind, const int *restrict d) {
    int ok = 1;
    for (int i = 0; i < n; ++i) {
        ok &= ((i == ind) || (d[i] == 0));
    }
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(int n, int ind, const int *restrict d)
{
    if (n <= 0) {
        return 1;
    }

    if ((unsigned)ind < (unsigned)n) {
        int i = 0;
        while (i < ind) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(ind - i));
            vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vd, 0, vl);
            if (__riscv_vfirst_m_b32(m_nz, vl) >= 0) {
                return 0;
            }
            i += (int)vl;
        }

        i = ind + 1;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vd, 0, vl);
            if (__riscv_vfirst_m_b32(m_nz, vl) >= 0) {
                return 0;
            }
            i += (int)vl;
        }

        return 1;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vd, 0, vl);
        if (__riscv_vfirst_m_b32(m_nz, vl) >= 0) {
            return 0;
        }
        i += (int)vl;
    }

    return 1;
}
