/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1484
 * Dataset record id: teacher::codenet_356790eb6831565a_simple_seed::grounded_direct_v1
 * sample_id: codenet_356790eb6831565a_simple_seed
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
int solve_simple_border(const unsigned char *mas, int *cnted, int h, int w) {
    int i;
    int limit;
    if (h <= 0 || w <= 0) return 0;
    cnted[0] = 1;
    limit = (h > w) ? h : w;
    for (i = 1; i < limit; ++i) {
        if (i < w) cnted[i] = mas[i] ? cnted[i - 1] : 0;
        if (i < h) cnted[i * w] = mas[i * w] ? cnted[(i - 1) * w] : 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_simple_border(const unsigned char *mas, int *cnted, int h, int w)
{
    if (h <= 0 || w <= 0) return 0;

    cnted[0] = 1;

    if (w > 1) {
        int row_cutoff = w;
        for (int i = 1; i < w; ++i) {
            if (mas[i] == 0) {
                row_cutoff = i;
                break;
            }
        }

        int i = 1;
        while (i < row_cutoff) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(row_cutoff - i));
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(cnted + i), v1, vl);
            i += (int)vl;
        }
        while (i < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - i));
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(cnted + i), v0, vl);
            i += (int)vl;
        }
    }

    if (h > 1) {
        int col_cutoff = h;
        for (int i = 1; i < h; ++i) {
            if (mas[(ptrdiff_t)i * (ptrdiff_t)w] == 0) {
                col_cutoff = i;
                break;
            }
        }

        ptrdiff_t byte_stride = (ptrdiff_t)w * (ptrdiff_t)sizeof(int32_t);
        int i = 1;
        while (i < col_cutoff) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(col_cutoff - i));
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(cnted + (ptrdiff_t)i * (ptrdiff_t)w), byte_stride, v1, vl);
            i += (int)vl;
        }
        while (i < h) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - i));
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(cnted + (ptrdiff_t)i * (ptrdiff_t)w), byte_stride, v0, vl);
            i += (int)vl;
        }
    }

    return 1;
}
