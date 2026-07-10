/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2406
 * Dataset record id: teacher::codenet_57538b2f5bb236ba_simple_seed::grounded_direct_v1
 * sample_id: codenet_57538b2f5bb236ba_simple_seed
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
void simple_seed_sort_copy(int *restrict array, char *restrict max, int l) {
    for (int i = 0; i + 1 < l; ++i) {
        int min_idx = i;
        for (int j = i + 1; j < l; ++j) {
            min_idx = (array[j] < array[min_idx]) ? j : min_idx;
        }
        int tmp = array[i];
        array[i] = array[min_idx];
        array[min_idx] = tmp;
    }

    for (int i = 0; i < l; ++i) {
        max[i] = (char)(array[l - 1 - i] + '0');
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_sort_copy(int *restrict array, char *restrict max, int l)
{
    for (int i = 0; i + 1 < l; ++i) {
        int min_idx = i;
        for (int j = i + 1; j < l; ++j) {
            min_idx = (array[j] < array[min_idx]) ? j : min_idx;
        }

        int tmp = array[i];
        array[i] = array[min_idx];
        array[min_idx] = tmp;
    }

    for (int i = 0; i < l; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));

        const int32_t *base = (const int32_t *)(array + (l - 1 - i));
        ptrdiff_t stride = -(ptrdiff_t)sizeof(int);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride, vl);

        vint32m1_t vch32 = __riscv_vadd_vx_i32m1(v, (int32_t)'0', vl);
        vint16mf2_t vch16 = __riscv_vnsra_wx_i16mf2(vch32, 0, vl);
        vint8mf4_t vch8 = __riscv_vnsra_wx_i8mf4(vch16, 0, vl);
        __riscv_vse8_v_i8mf4((int8_t *)(max + i), vch8, vl);

        i += (int)vl;
    }
}
