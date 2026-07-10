/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5923
 * Dataset record id: teacher::codenet_fcad11cd44372a44_simple_seed::grounded_direct_v1
 * sample_id: codenet_fcad11cd44372a44_simple_seed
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
void simple_seed_step(int x, int max, int *restrict array, int *restrict v, int *restrict k) {
    int n = 0;
    for (int i = 0; i < x; ++i) {
        n = n * 10 + array[i];
    }

    int min = n;
    int diff = max - min;

    int place = 1;
    for (int i = 1; i < x; ++i) {
        place *= 10;
    }

    for (int i = 0; i < x; ++i) {
        array[i] = (diff / place) % 10;
        place /= 10;
    }

    v[*k] = diff;
    *k += 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_step(int x, int max, int *restrict array, int *restrict v, int *restrict k)
{
    int n = 0;
    for (int i = 0; i < x; ++i) {
        n = n * 10 + array[i];
    }

    int diff = max - n;

    if (x > 0 && x <= 10) {
        static const int32_t pow10[10] = { 1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000,
                                           1000000000 };
        ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int32_t);

        for (int i = 0; i < x; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(x - i));
            vint32m1_t vdiff = __riscv_vmv_v_x_i32m1((int32_t)diff, vl);
            vint32m1_t vplace = __riscv_vlse32_v_i32m1(&pow10[(x - 1) - i], neg_stride, vl);
            vint32m1_t vquot = __riscv_vdiv_vv_i32m1(vdiff, vplace, vl);
            vint32m1_t vdigit = __riscv_vrem_vx_i32m1(vquot, 10, vl);
            __riscv_vse32_v_i32m1((int32_t *)(array + i), vdigit, vl);
            i += (int)vl;
        }
    } else {
        int place = 1;
        for (int i = 1; i < x; ++i) {
            place *= 10;
        }
        for (int i = 0; i < x; ++i) {
            array[i] = (diff / place) % 10;
            place /= 10;
        }
    }

    v[*k] = diff;
    *k += 1;
}
