/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7180
 * Dataset record id: teacher::codenet_51579dccc7aa3115_simple_seed::whitelist_strict_v1
 * sample_id: codenet_51579dccc7aa3115_simple_seed
 * split: val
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
void fill_row_zeros_from_above(int i, int (*restrict a)[5]) {
    for (int j = 0; j < 5; ++j) {
        if (a[i][j] == 0) {
            int h = i - 1;
            while (h > 0 && a[h][j] == 0) {
                --h;
            }
            if (h >= 0 && a[h][j] != 0) {
                a[i][j] = a[h][j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_row_zeros_from_above(int i, int (*restrict a)[5])
{
    if (i <= 0) {
        return;
    }

    const size_t vl = __riscv_vsetvl_e32m1(5);
    int32_t *rowp = (int32_t *)(a[i]);

    vint32m1_t res = __riscv_vle32_v_i32m1((const int32_t *)rowp, vl);
    vbool32_t need = __riscv_vmseq_vx_i32m1_b32(res, 0, vl);
    if (__riscv_vcpop_m_b32(need, vl) == 0) {
        return;
    }

    for (int h = i - 1; h > 0; --h) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a[h]), vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vbool32_t found = __riscv_vmand_mm_b32(need, nz, vl);
        res = __riscv_vmerge_vvm_i32m1(res, v, found, vl);

        vbool32_t z = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        need = __riscv_vmand_mm_b32(need, z, vl);
        if (__riscv_vcpop_m_b32(need, vl) == 0) {
            break;
        }
    }

    if (__riscv_vcpop_m_b32(need, vl) != 0) {
        vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(a[0]), vl);
        vbool32_t nz0 = __riscv_vmsne_vx_i32m1_b32(v0, 0, vl);
        vbool32_t found0 = __riscv_vmand_mm_b32(need, nz0, vl);
        res = __riscv_vmerge_vvm_i32m1(res, v0, found0, vl);
    }

    __riscv_vse32_v_i32m1(rowp, res, vl);
}
