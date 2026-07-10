/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1131
 * Dataset record id: teacher::codenet_27d67c7936d77ab3_simple_seed::grounded_direct_v1
 * sample_id: codenet_27d67c7936d77ab3_simple_seed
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
int simple_column_score(const int *pan, int R, int C) {
    int sum = 0;
    for (int i = 0; i < C; ++i) {
        int num = 0;
        for (int j = 0; j < R; ++j) {
            if (pan[j * C + i] == 1) {
                ++num;
            }
        }
        sum += (num > (R - num)) ? num : (R - num);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_column_score(const int *pan, int R, int C)
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    int sum = 0;
    int i = 0;
    while (i < C) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < R; ++j) {
            const int32_t *rowp = (const int32_t *)(pan + (size_t)j * (size_t)C + (size_t)i);
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t is_one = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(is_one, vcnt, 1, vl);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vcnt, R, vl);
        vint32m1_t vscore = __riscv_vmax_vv_i32m1(vcnt, vother, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vscore, vzero, vl);

        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vred, (size_t)1);
        sum += (int)tmp;

        i += (int)vl;
    }

    return sum;
}
