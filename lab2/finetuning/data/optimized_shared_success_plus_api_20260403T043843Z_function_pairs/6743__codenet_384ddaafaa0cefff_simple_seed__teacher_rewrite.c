/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6743
 * Dataset record id: teacher::codenet_384ddaafaa0cefff_simple_seed::grounded_direct_v1
 * sample_id: codenet_384ddaafaa0cefff_simple_seed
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
void fill_row_from_above_nonzero(int rows, int cols, int row, int *restrict a) {
    if (a == 0 || cols <= 0 || row < 0 || row >= rows) {
        return;
    }
    for (int j = 0; j < cols; ++j) {
        int idx = row * cols + j;
        if (a[idx] == 0) {
            int k = row;
            while (k >= 0 && a[k * cols + j] == 0) {
                --k;
            }
            if (k >= 0) {
                a[idx] = a[k * cols + j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_row_from_above_nonzero(int rows, int cols, int row, int *restrict a)
{
    #include <stddef.h>
    #include <stdint.h>
    #include <riscv_vector.h>

    if (a == 0 || cols <= 0 || row < 0 || row >= rows) {
        return;
    }

    int row_base = row * cols;
    int32_t *a32 = (int32_t *)a;

    for (int j = 0; j < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
        int32_t *curp = a32 + row_base + j;

        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)curp, vl);
        vbool32_t need = __riscv_vmseq_vx_i32m1_b32(vcur, (int32_t)0, vl);

        for (int k = row - 1; k >= 0; --k) {
            if (__riscv_vcpop_m_b32(need, vl) == 0) break;

            int32_t *abp = a32 + k * cols + j;
            vint32m1_t vab = __riscv_vle32_v_i32m1((const int32_t *)abp, vl);

            vbool32_t ab_nz = __riscv_vmsne_vx_i32m1_b32(vab, (int32_t)0, vl);
            vbool32_t fill = __riscv_vmand_mm_b32(need, ab_nz, vl);

            vcur = __riscv_vmerge_vvm_i32m1(vcur, vab, fill, vl);
            vbool32_t ab_z = __riscv_vmseq_vx_i32m1_b32(vab, (int32_t)0, vl);
            need = __riscv_vmand_mm_b32(need, ab_z, vl);
        }

        __riscv_vse32_v_i32m1(curp, vcur, vl);
        j += (int)vl;
    }
}
