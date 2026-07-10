/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1262
 * Dataset record id: teacher::codenet_2d2129d50dd8e4f7_simple_seed::grounded_direct_v1
 * sample_id: codenet_2d2129d50dd8e4f7_simple_seed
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
void move_zeros_to_top_5cols(int n, int a[restrict][5]) {
    for (int i = 0; i < 5; ++i) {
        int pos = n - 1;
        for (int j = n - 1; j >= 0; --j) {
            int v = a[j][i];
            if (v != 0) {
                a[pos][i] = v;
                --pos;
            }
        }
        for (int j = 0; j <= pos; ++j) {
            a[j][i] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_zeros_to_top_5cols(int n, int a[restrict][5])
{
    if (n <= 0) {
        return;
    }

    int32_t *restrict base = (int32_t *)(void *)&a[0][0];
    const ptrdiff_t byte_stride = (ptrdiff_t)5 * (ptrdiff_t)sizeof(int32_t);

    for (int col = 0; col < 5; ++col) {
        int write = n;
        int i = n;

        while (i > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)i);
            i -= (int)vl;

            int32_t *colp = base + (size_t)i * (size_t)5 + (size_t)col;
            vint32m1_t vcol = __riscv_vlse32_v_i32m1(colp, byte_stride, vl);

            vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(vcol, 0, vl);
            size_t selected = __riscv_vcpop_m_b32(keep, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(colp, byte_stride, vzero, vl);

            if (selected) {
                write -= (int)selected;
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(vcol, keep, vl);
                int32_t *dst = base + (size_t)write * (size_t)5 + (size_t)col;
                __riscv_vsse32_v_i32m1(dst, byte_stride, packed, selected);
            }
        }
    }
}
