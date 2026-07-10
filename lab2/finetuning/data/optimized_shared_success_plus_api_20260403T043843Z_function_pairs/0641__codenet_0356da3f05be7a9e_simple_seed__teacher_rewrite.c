/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0641
 * Dataset record id: teacher::codenet_0356da3f05be7a9e_simple_seed::grounded_direct_v1
 * sample_id: codenet_0356da3f05be7a9e_simple_seed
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
void push_nonzero_to_row_end(int a[5][10]) {
    for (int row = 0; row < 5; ++row) {
        int write = 9;
        for (int col = 9; col >= 0; --col) {
            int v = a[row][col];
            int nz = (v != 0);
            a[row][write] = nz ? v : a[row][write];
            write -= nz;
        }
        for (int col = write; col >= 0; --col) {
            a[row][col] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void push_nonzero_to_row_end(int a[5][10]) {
    for (int row = 0; row < 5; ++row) {
        size_t vl = __riscv_vsetvl_e32m4(10);
        vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)a[row], vl);
        vbool8_t nz = __riscv_vmsne_vx_i32m4_b8(v, 0, vl);
        size_t nnz = __riscv_vcpop_m_b8(nz, vl);
        vint32m4_t packed = __riscv_vcompress_vm_i32m4(v, nz, vl);

        size_t z = (size_t)10 - nnz;
        if (z) {
            size_t vlz = __riscv_vsetvl_e32m4(z);
            vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vlz);
            __riscv_vse32_v_i32m4((int32_t *)a[row], vzero, vlz);
        }
        if (nnz) {
            size_t vln = __riscv_vsetvl_e32m4(nnz);
            __riscv_vse32_v_i32m4((int32_t *)&a[row][(int)z], packed, vln);
        }
    }
}
