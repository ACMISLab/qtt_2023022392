/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5492
 * Dataset record id: teacher::codenet_da306a04ac17fb3b_simple_seed::grounded_direct_v1
 * sample_id: codenet_da306a04ac17fb3b_simple_seed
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
void shuffle(int *data, int x, int y, int *dst) {
    if (x <= 0 || y <= 0) {
        return;
    }
    for (int i = x - 1; i < x - 1 + y; ++i) {
        dst[i - x + 1] = data[i];
    }
    for (int i = x - 2; i >= 0; --i) {
        data[i + y] = data[i];
    }
    for (int i = 0; i < y; ++i) {
        data[i] = dst[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shuffle(int *data, int x, int y, int *dst)
{
    if (x <= 0 || y <= 0) {
        return;
    }

    int32_t *data32 = (int32_t *)data;
    int32_t *dst32 = (int32_t *)dst;
    int32_t *data32_y = data32 + y;
    const int32_t *src32 = data32 + (x - 1);

    {
        int i = 0;
        while (i < y) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(y - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(src32 + i, vl);
            __riscv_vse32_v_i32m1(dst32 + i, v, vl);
            i += (int)vl;
        }
    }

    {
        int remaining = x - 1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            int start = remaining - (int)vl;
            vint32m1_t v = __riscv_vle32_v_i32m1(data32 + start, vl);
            __riscv_vse32_v_i32m1(data32_y + start, v, vl);
            remaining = start;
        }
    }

    {
        int i = 0;
        while (i < y) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(y - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(dst32 + i, vl);
            __riscv_vse32_v_i32m1(data32 + i, v, vl);
            i += (int)vl;
        }
    }
}
