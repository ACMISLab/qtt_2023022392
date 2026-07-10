/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5337
 * Dataset record id: teacher::codenet_d40e809e1852e1e2_simple_seed::grounded_direct_v1
 * sample_id: codenet_d40e809e1852e1e2_simple_seed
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
void update_senbei_answer(int n, int height, int width, const int array[height], const int senbei[2][height][width], int *ans) {
    if (n == height) {
        int addtable = 0;
        for (int i = 0; i < width; i++) {
            int table = 0;
            for (int j = 0; j < height; j++) {
                table += senbei[array[j]][j][i];
            }
            addtable += (table > (height - table)) ? table : (height - table);
        }
        *ans = (addtable > *ans) ? addtable : *ans;
        return;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_senbei_answer(int n, int height, int width, const int array[height], const int senbei[2][height][width], int *ans)
{
    if (n != height) {
        return;
    }

    int addtable = 0;
    if (width > 0) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)width);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vheight = __riscv_vmv_v_x_i32m1(height, vl);

        for (int i = 0; i < width; i += (int)vl) {
            const int remaining = width - i;
            const vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

            vint32m1_t vtable = __riscv_vmv_v_x_i32m1(0, vl);
            for (int j = 0; j < height; ++j) {
                const int idx = array[j];
                const int32_t *base = (const int32_t *)&senbei[idx][j][i];
                const vint32m1_t vrow = __riscv_vle32_v_i32m1_m(mask, base, vl);
                vtable = __riscv_vadd_vv_i32m1(vtable, vrow, vl);
            }

            const vint32m1_t vother = __riscv_vsub_vv_i32m1(vheight, vtable, vl);
            const vint32m1_t vmaxv = __riscv_vmax_vv_i32m1(vtable, vother, vl);
            vacc = __riscv_vadd_vv_i32m1_m(mask, vacc, vmaxv, vl);
        }

        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        addtable = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    *ans = (addtable > *ans) ? addtable : *ans;
}
