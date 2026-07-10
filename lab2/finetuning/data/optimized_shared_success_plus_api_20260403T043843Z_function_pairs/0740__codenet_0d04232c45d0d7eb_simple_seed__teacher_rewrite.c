/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0740
 * Dataset record id: teacher::codenet_0d04232c45d0d7eb_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d04232c45d0d7eb_simple_seed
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
int simple_seed(int *restrict stone_row, int width, int *restrict sum_out) {
    int sum = 0;
    int num = 1;
    int flag = 0;

    for (int w = 0; w + 1 < width; ++w) {
        if (stone_row[w] == stone_row[w + 1]) {
            num++;
        } else if (num >= 3) {
            sum += num * stone_row[w];
            for (int k = 0; k < num && w + k < width; ++k) {
                stone_row[w + k] = 0;
            }
            num = 1;
            flag++;
        } else {
            num = 1;
        }
    }

    *sum_out = sum;
    return flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict stone_row, int width, int *restrict sum_out)
{
    int sum = 0;
    int num = 1;
    int flag = 0;

    for (int w = 0; w + 1 < width; ++w) {
        if (stone_row[w] == stone_row[w + 1]) {
            num++;
        } else if (num >= 3) {
            int value = stone_row[w];
            sum += num * value;

            int start = w;
            int to_zero = num;
            int max_zero = width - start;
            if (to_zero > max_zero) to_zero = max_zero;

            int32_t *dst = (int32_t *)(stone_row + start);
            for (int i = 0; i < to_zero; ) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(to_zero - i));
                vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
                __riscv_vse32_v_i32m8(dst + i, vz, vl);
                i += (int)vl;
            }

            num = 1;
            flag++;
        } else {
            num = 1;
        }
    }

    *sum_out = sum;
    return flag;
}
