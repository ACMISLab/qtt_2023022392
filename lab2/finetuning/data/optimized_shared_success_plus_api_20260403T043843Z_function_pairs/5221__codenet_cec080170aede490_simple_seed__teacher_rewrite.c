/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5221
 * Dataset record id: teacher::codenet_cec080170aede490_simple_seed::grounded_direct_v1
 * sample_id: codenet_cec080170aede490_simple_seed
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
void adjust(int r, int c, int *linemap) {
    for (int j = 0; j < c; j++) {
        int num0 = 0, num1 = 0;
        for (int k = 0; k < r; k++) {
            if (linemap[k * c + j]) num1++;
            else num0++;
        }
        if (num0 > num1) {
            for (int k = 0; k < r; k++) {
                linemap[k * c + j] = 1 - linemap[k * c + j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void adjust(int r, int c, int *linemap)
{
    if (r <= 0 || c <= 0) return;

    int32_t *counts = (int32_t *)__builtin_alloca((size_t)c * sizeof(int32_t));
    unsigned char *flip = (unsigned char *)__builtin_alloca((size_t)c);

    {
        int32_t *p = counts;
        int n = c;
        while (n > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)n);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(p, z, vl);
            p += vl;
            n -= (int)vl;
        }
    }

    for (int k = 0; k < r; k++) {
        int32_t *row = (int32_t *)linemap + (size_t)k * (size_t)c;
        int j = 0;
        while (j < c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
            vint32m1_t x = __riscv_vle32_v_i32m1(row + j, vl);
            vint32m1_t s = __riscv_vle32_v_i32m1(counts + j, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(x, 0, vl);
            s = __riscv_vadd_vx_i32m1_m(m_nz, s, 1, vl);
            __riscv_vse32_v_i32m1(counts + j, s, vl);
            j += (int)vl;
        }
    }

    int any_flip = 0;
    for (int j = 0; j < c; j++) {
        int32_t num1 = counts[j];
        unsigned char f = (unsigned char)((2 * num1) < r);
        flip[j] = f;
        any_flip |= (int)f;
    }
    if (!any_flip) return;

    for (int k = 0; k < r; k++) {
        int32_t *row = (int32_t *)linemap + (size_t)k * (size_t)c;
        int j = 0;
        while (j < c) {
            unsigned char f = flip[j];
            int j2 = j + 1;
            while (j2 < c && flip[j2] == f) j2++;

            if (f) {
                int32_t *p = row + j;
                int n = j2 - j;
                while (n > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                    vint32m1_t x = __riscv_vle32_v_i32m1(p, vl);
                    vint32m1_t y = __riscv_vmul_vx_i32m1(x, -1, vl);
                    y = __riscv_vadd_vx_i32m1(y, 1, vl);
                    __riscv_vse32_v_i32m1(p, y, vl);
                    p += vl;
                    n -= (int)vl;
                }
            }

            j = j2;
        }
    }
}
