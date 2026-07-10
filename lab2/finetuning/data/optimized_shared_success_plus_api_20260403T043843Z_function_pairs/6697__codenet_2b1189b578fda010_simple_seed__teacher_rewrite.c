/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6697
 * Dataset record id: teacher::codenet_2b1189b578fda010_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b1189b578fda010_simple_seed
 * split: val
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
void simple_seed(int l, int *restrict x) {
    int i, j;
    int maxi, mini, temp;

    for (i = 1; i <= l; ++i) {
        for (j = i + 1; j <= l; ++j) {
            int xi = x[i];
            int xj = x[j];
            int swap_needed = xi < xj;
            x[i] = swap_needed ? xj : xi;
            x[j] = swap_needed ? xi : xj;
        }
    }

    maxi = (l >= 1) ? x[1] : 0;
    mini = (l >= 1) ? x[l] : 0;
    temp = maxi - mini;
    (void)temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int l, int *restrict x)
{
    for (int i = 1; i <= l; ++i) {
        int32_t xi = x[i];
        int j = i + 1;

        while (j <= l) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(l - j + 1));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + j), vl);

            vint32m1_t vp = __riscv_vmax_vx_i32m1(vx, xi, vl);
            for (size_t s = 1; s < vl; ++s) {
                vint32m1_t shifted = __riscv_vslide1up_vx_i32m1(vp, xi, vl);
                vp = __riscv_vmax_vv_i32m1(vp, shifted, vl);
            }

            vint32m1_t prev = __riscv_vslide1up_vx_i32m1(vp, xi, vl);
            vbool32_t do_swap = __riscv_vmsgt_vv_i32m1_b32(vx, prev, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vx, prev, do_swap, vl);
            __riscv_vse32_v_i32m1((int32_t *)(x + j), vout, vl);

            vint32m1_t lastv = __riscv_vslidedown_vx_i32m1(vp, vl - 1, vl);
            xi = __riscv_vmv_x_s_i32m1_i32(lastv);

            j += (int)vl;
        }

        x[i] = (int)xi;
    }

    int maxi = (l >= 1) ? x[1] : 0;
    int mini = (l >= 1) ? x[l] : 0;
    int temp = maxi - mini;
    (void)temp;
}
