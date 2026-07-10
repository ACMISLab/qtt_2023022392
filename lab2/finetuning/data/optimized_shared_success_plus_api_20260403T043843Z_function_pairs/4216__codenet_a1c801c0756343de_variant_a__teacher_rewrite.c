/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4216
 * Dataset record id: teacher::codenet_a1c801c0756343de_variant_a::grounded_direct_v1
 * sample_id: codenet_a1c801c0756343de_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int prune_and_accumulate_strided(const int *input, int n, int gate, int *work) {
    if (input == 0 || work == 0 || n <= 0) {
        return 0;
    }

    int total = 0;
    for (int i = 0; i < n; ++i) {
        int v = input[i];
        work[i] = (v > 0) ? v : 0;
    }

    for (int i = 1; i < n; ++i) {
        int pivot = work[i];
        if (pivot >= gate) {
            total += pivot;
            int step = i + 1;
            int decay = (pivot >> 2) + 1;
            for (int j = i + step; j < n; j += step) {
                int *cell = work + j;
                if (*cell > decay) {
                    *cell -= decay;
                } else {
                    *cell = 0;
                }
            }
        } else if ((i & 1) == 0 && pivot > 0) {
            total += pivot >> 1;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_and_accumulate_strided(const int *input, int n, int gate, int *work)
{
    if (input == 0 || work == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(input + i), vl);
        vin = __riscv_vmax_vx_i32m1(vin, 0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(work + i), vin, vl);
        i += (int)vl;
    }

    int total = 0;
    for (int i = 1; i < n; ++i) {
        int pivot = work[i];
        if (pivot >= gate) {
            total += pivot;
            int step = i + 1;
            int decay = (pivot >> 2) + 1;
            int j0 = i + step;
            if (j0 < n) {
                int count = (n - 1 - j0) / step + 1;
                int j = j0;
                ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
                while (count > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                    vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(work + j), byte_stride, vl);
                    v = __riscv_vsub_vx_i32m1(v, decay, vl);
                    v = __riscv_vmax_vx_i32m1(v, 0, vl);
                    __riscv_vsse32_v_i32m1((int32_t *)(work + j), byte_stride, v, vl);
                    count -= (int)vl;
                    j += (int)vl * step;
                }
            }
        } else if ((i & 1) == 0 && pivot > 0) {
            total += pivot >> 1;
        }
    }

    return total;
}
