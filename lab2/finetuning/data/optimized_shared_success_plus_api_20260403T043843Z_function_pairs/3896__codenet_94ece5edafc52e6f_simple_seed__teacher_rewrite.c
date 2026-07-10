/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3896
 * Dataset record id: teacher::codenet_94ece5edafc52e6f_simple_seed::grounded_direct_v1
 * sample_id: codenet_94ece5edafc52e6f_simple_seed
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
void merge_split_arrays(const int *x, int nx, const int *y, int ny, int *all) {
    int pos = nx + ny;
    for (int i = nx - 1; i >= 0; --i) {
        all[--pos] = x[i];
    }
    for (int i = ny - 1; i >= 0; --i) {
        all[--pos] = y[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_split_arrays(const int *x, int nx, const int *y, int ny, int *all)
{
    if (nx < 0 || ny < 0) {
        int pos = nx + ny;
        for (int i = nx - 1; i >= 0; --i) {
            all[--pos] = x[i];
        }
        for (int i = ny - 1; i >= 0; --i) {
            all[--pos] = y[i];
        }
        return;
    }

    int pos = nx + ny;

    int i = nx;
    while (i > 0) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)i);
        i -= (int)vl;
        pos -= (int)vl;
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(x + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(all + pos), v, vl);
    }

    i = ny;
    while (i > 0) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)i);
        i -= (int)vl;
        pos -= (int)vl;
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(y + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(all + pos), v, vl);
    }
}
