/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2848
 * Dataset record id: teacher::codenet_68b3bfbdbcd9a010_simple_seed::grounded_direct_v1
 * sample_id: codenet_68b3bfbdbcd9a010_simple_seed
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
void settle_column(int h, int w, int j, int t[restrict h][w]) {
    for (int i = h - 2; i >= 0; --i) {
        if (t[i][j] != 0) {
            int ti;
            for (ti = i + 1; ti < h && t[ti][j] == 0; ++ti) {
            }
            ti--;
            if (i != ti) {
                t[ti][j] = t[i][j];
                t[i][j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void settle_column(int h, int w, int j, int t[restrict h][w])
{
    if (h <= 1) {
        return;
    }

    ptrdiff_t row_stride_bytes = (ptrdiff_t)w * (ptrdiff_t)sizeof(int);
    int tmp[h];

    int write = 0;
    for (int i = 0; i < h; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(h - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)&t[i][j], row_stride_bytes, vl);
        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t v_comp = __riscv_vcompress_vm_i32m1(v, m_nz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(tmp + write), v_comp, vl);
        write += (int)__riscv_vcpop_m_b32(m_nz, vl);
        i += (int)vl;
    }

    int nonzero_count = write;
    int top = h - nonzero_count;

    for (int i = 0; i < top; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(top - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)&t[i][j], row_stride_bytes, vzero, vl);
        i += (int)vl;
    }

    for (int i = 0; i < nonzero_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nonzero_count - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + i), vl);
        __riscv_vsse32_v_i32m1((int32_t *)&t[top + i][j], row_stride_bytes, v, vl);
        i += (int)vl;
    }
}
