/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3908
 * Dataset record id: teacher::codenet_95786a83338bf998_simple_seed::grounded_direct_v1
 * sample_id: codenet_95786a83338bf998_simple_seed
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
void Del(int y, int x, int n, int width, int *restrict field) {
    for (int j = y; j > 0; --j) {
        int dst = j * width + x;
        int src = (j - 1) * width + x;
        for (int i = 0; i < n; ++i) {
            field[dst + i] = field[src + i];
        }
    }
    for (int i = 0; i < n; ++i) {
        field[x + i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Del(int y, int x, int n, int width, int *restrict field)
{
    int32_t *f = (int32_t *)field;
    for (int j = y; j > 0; --j) {
        int32_t *dstp = f + (j * width + x);
        const int32_t *srcp = f + ((j - 1) * width + x);

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(srcp + i, vl);
            __riscv_vse32_v_i32m1(dstp + i, v, vl);
            i += (int)vl;
        }
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(f + x + i, vz, vl);
        i += (int)vl;
    }
}
