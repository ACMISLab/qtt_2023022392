/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4802
 * Dataset record id: teacher::codenet_bb3a58ed1a8390ee_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb3a58ed1a8390ee_simple_seed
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
void build_max_min_from_digits(int *restrict v, int n, int *restrict maximum_out, int *restrict minimum_out) {
    for (int i = 1; i < n; ++i) {
        int key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = key;
    }

    int maximum = 0;
    int minimum = 0;
    for (int i = 0; i < n; ++i) {
        maximum *= 10;
        minimum *= 10;
        maximum += v[n - i - 1];
        minimum += v[i];
    }

    int pow = 1;
    (void)pow;

    *maximum_out = maximum;
    *minimum_out = minimum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_max_min_from_digits(int *restrict v, int n, int *restrict maximum_out, int *restrict minimum_out)
{
    for (int i = 1; i < n; ++i) {
        int key = v[i];

        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            --j;
        }
        int insert = j + 1;

        if (insert != i) {
            int dst_end = i;
            while (dst_end > insert) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(dst_end - insert));
                int start = dst_end - (int)vl;

                vint32m8_t tmp = __riscv_vle32_v_i32m8((const int32_t *)(v + start), vl);
                __riscv_vse32_v_i32m8((int32_t *)(v + start + 1), tmp, vl);

                dst_end = start;
            }
            v[insert] = key;
        }
    }

    int maximum = 0;
    int minimum = 0;
    for (int i = 0; i < n; ++i) {
        maximum *= 10;
        minimum *= 10;
        maximum += v[n - i - 1];
        minimum += v[i];
    }

    int pow = 1;
    (void)pow;

    *maximum_out = maximum;
    *minimum_out = minimum;
}
