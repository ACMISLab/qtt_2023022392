/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2938
 * Dataset record id: teacher::codenet_6ca51c32b3ed5367_variant_a::grounded_direct_v1
 * sample_id: codenet_6ca51c32b3ed5367_variant_a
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
int sieve_stride_select_reduce(int n, const int *values, int stride, unsigned char *alive, int *selected_idx, int *selected_prefix_sum) {
    if (n <= 1 || stride <= 0 || values == 0 || alive == 0 || selected_idx == 0 || selected_prefix_sum == 0) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        alive[i] = 1;
    }
    alive[0] = 0;
    alive[1] = 0;

    int count = 0;
    int acc = 0;

    for (int i = 2; i <= n; ++i) {
        int vi = values[(i - 1) * stride];

        if (alive[i]) {
            acc += vi;
            if ((vi & 1) != 0) {
                acc += i;
            }

            selected_idx[count] = i;
            selected_prefix_sum[count] = acc;
            ++count;

            for (int j = i + i; j <= n; j += i) {
                if (alive[j]) {
                    int vj = values[(j - 1) * stride];
                    alive[j] = 0;
                    if (vj < 0) {
                        acc += (-vj) % (i + 1);
                    }
                }
            }
        } else if ((i % 3) == 0 && vi > 0) {
            acc -= vi / 3;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_select_reduce(int n, const int *values, int stride, unsigned char *alive, int *selected_idx, int *selected_prefix_sum)
{
    if (n <= 1 || stride <= 0 || values == 0 || alive == 0 || selected_idx == 0 || selected_prefix_sum == 0) {
        return 0;
    }

    for (int idx = 0; idx <= n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)((n + 1) - idx));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(alive + idx), vone, vl);
        idx += (int)vl;
    }
    alive[0] = 0;
    alive[1] = 0;

    int count = 0;
    int acc = 0;

    for (int i = 2; i <= n; ++i) {
        int vi = values[(i - 1) * stride];

        if (alive[i]) {
            acc += vi;
            if ((vi & 1) != 0) {
                acc += i;
            }

            selected_idx[count] = i;
            selected_prefix_sum[count] = acc;
            ++count;

            for (int j = i + i; j <= n; j += i) {
                if (alive[j]) {
                    int vj = values[(j - 1) * stride];
                    alive[j] = 0;
                    if (vj < 0) {
                        acc += (-vj) % (i + 1);
                    }
                }
            }
        } else if ((i % 3) == 0 && vi > 0) {
            acc -= vi / 3;
        }
    }

    return count;
}
