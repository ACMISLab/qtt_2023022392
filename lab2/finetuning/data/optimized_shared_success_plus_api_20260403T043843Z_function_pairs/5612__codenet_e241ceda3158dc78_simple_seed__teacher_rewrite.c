/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5612
 * Dataset record id: teacher::codenet_e241ceda3158dc78_simple_seed::grounded_direct_v1
 * sample_id: codenet_e241ceda3158dc78_simple_seed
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
void fill_from_above(int rows, int cols, int i, int *restrict pazle) {
    int k = 0;
    while (k < rows) {
        int idx = k * cols + i;
        if (pazle[idx] == 0) {
            int g = k - 1;
            int found = 0;
            int value = 0;
            while (g >= 0 && !found) {
                value = pazle[g * cols + i];
                found = (value != 0);
                --g;
            }
            if (found) {
                pazle[idx] = value;
            }
        }
        ++k;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_from_above(int rows, int cols, int i, int *restrict pazle)
{
    int last = 0;
    int have = 0;
    const long stride = (long)cols * (long)sizeof(int32_t);

    for (int k = 0; k < rows; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - k));
        int idx0 = k * cols + i;

        if (have && pazle[idx0] == 0) {
            pazle[idx0] = last;
        }

        vint32m1_t y;
        if (stride == (long)sizeof(int32_t)) {
            y = __riscv_vle32_v_i32m1((const int32_t *)(pazle + idx0), vl);
        } else {
            y = __riscv_vlse32_v_i32m1((const int32_t *)(pazle + idx0), stride, vl);
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, y, shift, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(y, 0, vl);
            y = __riscv_vmerge_vvm_i32m1(y, shifted, m, vl);
        }

        if (stride == (long)sizeof(int32_t)) {
            __riscv_vse32_v_i32m1((int32_t *)(pazle + idx0), y, vl);
        } else {
            __riscv_vsse32_v_i32m1((int32_t *)(pazle + idx0), stride, y, vl);
        }

        int idx_last = (k + (int)vl - 1) * cols + i;
        last = pazle[idx_last];
        have = (last != 0);
        k += (int)vl;
    }
}
