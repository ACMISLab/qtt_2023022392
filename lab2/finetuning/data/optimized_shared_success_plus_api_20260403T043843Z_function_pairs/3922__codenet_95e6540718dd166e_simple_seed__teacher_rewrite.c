/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3922
 * Dataset record id: teacher::codenet_95e6540718dd166e_simple_seed::grounded_direct_v1
 * sample_id: codenet_95e6540718dd166e_simple_seed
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
void compact_grid_columns(int rows, int cols, int *restrict grid) {
    for (int j = 0; j < cols; ++j) {
        int top = rows - 1;
        for (int i = rows - 1; i >= 0; --i) {
            int v = grid[i * cols + j];
            int keep = (v != 0);
            int dst = top * cols + j;
            grid[dst] = keep ? v : grid[dst];
            top -= keep;
        }
        for (int i = top; i >= 0; --i) {
            grid[i * cols + j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_grid_columns(int rows, int cols, int *restrict grid)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    ptrdiff_t stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);

    for (int j = 0; j < cols; ++j) {
        int tmp[rows];
        size_t nnz = 0;

        for (int i = 0; i < rows; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));

            const int32_t *base = (const int32_t *)(grid + (ptrdiff_t)i * cols + j);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);

            vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, keep, vl);
            size_t k = (size_t)__riscv_vcpop_m_b32(keep, vl);

            if (k) {
                __riscv_vse32_v_i32m1((int32_t *)(tmp + nnz), packed, k);
                nnz += k;
            }

            i += (int)vl;
        }

        int start = rows - (int)nnz;

        for (int i = 0; i < start; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(start - i));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            int32_t *base = (int32_t *)(grid + (ptrdiff_t)i * cols + j);
            __riscv_vsse32_v_i32m1(base, stride_bytes, vzero, vl);
            i += (int)vl;
        }

        for (size_t off = 0; off < nnz; ) {
            size_t vl = __riscv_vsetvl_e32m1(nnz - off);
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(tmp + off), vl);
            int32_t *base = (int32_t *)(grid + (ptrdiff_t)(start + (int)off) * cols + j);
            __riscv_vsse32_v_i32m1(base, stride_bytes, vsrc, vl);
            off += vl;
        }
    }
}
