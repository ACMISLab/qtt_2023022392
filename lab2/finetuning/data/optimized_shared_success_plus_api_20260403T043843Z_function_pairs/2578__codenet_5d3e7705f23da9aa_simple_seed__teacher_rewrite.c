/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2578
 * Dataset record id: teacher::codenet_5d3e7705f23da9aa_simple_seed::grounded_direct_v1
 * sample_id: codenet_5d3e7705f23da9aa_simple_seed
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
void simple_seed(int h, int w, int x, int y, int *restrict a, void (*sima)(int, int)) {
    a[y * w + x] = 0;
    for (int k = 0; k < 9; ++k) {
        int i = k / 3 - 1;
        int j = k % 3 - 1;
        int nx = x + i;
        int ny = y + j;
        if (nx >= 0 && nx < w && ny >= 0 && ny < h && a[ny * w + nx] == 1) {
            sima(nx, ny);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int h, int w, int x, int y, int *restrict a, void (*sima)(int, int)) {
    a[y * w + x] = 0;

    if (w >= 3 && h >= 3 && x >= 1 && x + 1 < w && y >= 1 && y + 1 < h) {
        ptrdiff_t row_stride = (ptrdiff_t)w * (ptrdiff_t)sizeof(int);
        size_t vl = __riscv_vsetvl_e32m1(3);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

        for (int dx = -1; dx <= 1; ++dx) {
            int nx = x + dx;
            const int *base = a + (y - 1) * w + nx;

            vint32m1_t v = __riscv_vlse32_v_i32m1(base, row_stride, vl);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vint32m1_t vflag = __riscv_vmerge_vvm_i32m1(vzero, vone, m1, vl);

            int f0 = __riscv_vmv_x_s_i32m1_i32(vflag);
            int f1 = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vflag, 1, vl));
            int f2 = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vflag, 2, vl));

            if (f0) {
                sima(nx, y - 1);
            }
            if (f1) {
                sima(nx, y);
            }
            if (f2) {
                sima(nx, y + 1);
            }
        }
        return;
    }

    for (int k = 0; k < 9; ++k) {
        int i = k / 3 - 1;
        int j = k % 3 - 1;
        int nx = x + i;
        int ny = y + j;
        if (nx >= 0 && nx < w && ny >= 0 && ny < h && a[ny * w + nx] == 1) {
            sima(nx, ny);
        }
    }
}
