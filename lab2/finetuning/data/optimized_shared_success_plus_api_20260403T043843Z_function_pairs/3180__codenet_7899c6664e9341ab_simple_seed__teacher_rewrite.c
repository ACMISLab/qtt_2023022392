/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3180
 * Dataset record id: teacher::codenet_7899c6664e9341ab_simple_seed::grounded_direct_v1
 * sample_id: codenet_7899c6664e9341ab_simple_seed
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
int update_max_num_from_field(const int *field, int r, int c, int max_num) {
    int num = 0;

    for (int j = 0; j < c; j++) {
        int co_num = 0;
        for (int k = 0; k < r; k++) {
            co_num += field[k * c + j];
        }

        if (co_num <= r / 2) {
            num += r - co_num;
        } else {
            num += co_num; /*reverse*/
        }
    }

    if (max_num < num) {
        max_num = num;
    }

    return max_num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_max_num_from_field(const int *field, int r, int c, int max_num)
{
    int num = 0;

    for (int j = 0; j < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        const int *base = field + j;
        for (int k = 0; k < r; k++) {
            const int32_t *rowp = (const int32_t *)(base + k * c);
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vint32m1_t vrev = __riscv_vrsub_vx_i32m1(vsum, (int32_t)r, vl);
        vint32m1_t vbest = __riscv_vmax_vv_i32m1(vsum, vrev, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vbest, vzero, vl);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vred, 1);
        num += (int)tmp;

        j += (int)vl;
    }

    if (max_num < num) {
        max_num = num;
    }

    return max_num;
}
