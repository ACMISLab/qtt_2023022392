/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1872
 * Dataset record id: teacher::codenet_42f1ec42ffe3bb7d_simple_seed::grounded_direct_v1
 * sample_id: codenet_42f1ec42ffe3bb7d_simple_seed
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
int disappear(int x, int y, int c, int *restrict n, int *restrict field, int width) {
    int sx = x + 1;
    int row_base = y * width;
    int start = sx;

    while (sx < width && field[row_base + sx] == c) {
        (*n)++;
        sx++;
    }

    if (*n >= 3) {
        while (start < sx) {
            field[row_base + start] = 0;
            start++;
        }
        return 1;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int disappear(int x, int y, int c, int *restrict n, int *restrict field,
              int width)
{
    int sx = x + 1;
    int row_base = y * width;
    int start = sx;

    int count = *n;

    if (sx < width) {
        int *row = field + row_base;
        while (sx < width) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(width - sx));
            vint32m1_t v = __riscv_vle32_v_i32m1(row + sx, vl);
            vbool32_t neq = __riscv_vmsne_vx_i32m1_b32(v, c, vl);
            long pos = __riscv_vfirst_m_b32(neq, vl);
            if (pos < 0) {
                count += (int)vl;
                sx += (int)vl;
                continue;
            }
            count += (int)pos;
            sx += (int)pos;
            break;
        }

        if (count >= 3) {
            int idx = start;
            while (idx < sx) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(sx - idx));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(row + idx, vz, vl);
                idx += (int)vl;
            }
            *n = count;
            return 1;
        }
    }

    *n = count;
    return 0;
}
