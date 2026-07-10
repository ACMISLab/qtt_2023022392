/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6394
 * Dataset record id: teacher::codenet_a8b74f912f7464ab_simple_seed::skeleton_first_v1
 * sample_id: codenet_a8b74f912f7464ab_simple_seed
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
void compact_nonzero_right_5x10(int a[5][10]) {
    for (int i = 0; i < 5; ++i) {
        int write = 9;
        for (int j = 9; j >= 0; --j) {
            int v = a[i][j];
            if (v != 0) {
                a[i][write] = v;
                if (write != j) {
                    a[i][j] = 0;
                }
                --write;
            }
        }
        for (int j = write; j >= 0; --j) {
            a[i][j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_nonzero_right_5x10(int a[5][10])
{
    for (int i = 0; i < 5; ++i) {
        int32_t *row = (int32_t *)(void *)&a[i][0];
        size_t vl = __riscv_vsetvl_e32m4(10);

        vint32m4_t v = __riscv_vle32_v_i32m4(row, vl);
        vbool8_t m = __riscv_vmsne_vx_i32m4_b8(v, 0, vl);

        size_t nnz = (size_t)__riscv_vcpop_m_b8(m, vl);
        vint32m4_t vcomp = __riscv_vcompress_vm_i32m4(v, m, vl);

        vint32m4_t vout = __riscv_vmv_v_x_i32m4(0, vl);
        size_t offset = vl - nnz;
        vout = __riscv_vslideup_vx_i32m4(vout, vcomp, offset, vl);
        __riscv_vse32_v_i32m4(row, vout, vl);
    }
}
