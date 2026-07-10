/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1290
 * Dataset record id: teacher::codenet_2e05f10ba01ed880_simple_seed::grounded_direct_v1
 * sample_id: codenet_2e05f10ba01ed880_simple_seed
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
void flip_column(int *m, int rows, int cols, int j) {
    int cnt = 0;
    for (int i = 0; i < rows; ++i) {
        cnt += m[i * cols + j];
    }
    if (cnt > rows / 2) {
        for (int i = 0; i < rows; ++i) {
            m[i * cols + j] = 1 - m[i * cols + j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void flip_column(int *m, int rows, int cols, int j)
{
    if (rows <= 0) return;

    const ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);
    int32_t *base = (int32_t *)m + j;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)rows);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < rows; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
        const int32_t *p = base + (ptrdiff_t)i * (ptrdiff_t)cols;
        vint32m1_t v = __riscv_vlse32_v_i32m1(p, stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
    int32_t red_out[1];
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(red_out, red, vl1);
    int cnt = (int)red_out[0];

    if (cnt > rows / 2) {
        for (int i = 0; i < rows; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
            int32_t *p = base + (ptrdiff_t)i * (ptrdiff_t)cols;
            vint32m1_t v = __riscv_vlse32_v_i32m1(p, stride, vl);
            vint32m1_t vneg = __riscv_vmul_vx_i32m1(v, (int32_t)-1, vl);
            vint32m1_t vflip = __riscv_vadd_vx_i32m1(vneg, (int32_t)1, vl);
            __riscv_vsse32_v_i32m1(p, stride, vflip, vl);
            i += (int)vl;
        }
    }
}
