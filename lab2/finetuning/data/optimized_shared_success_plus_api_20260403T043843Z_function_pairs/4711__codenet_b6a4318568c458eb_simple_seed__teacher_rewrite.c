/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4711
 * Dataset record id: teacher::codenet_b6a4318568c458eb_simple_seed::grounded_direct_v1
 * sample_id: codenet_b6a4318568c458eb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int simple_seed_update(int *arr, int m, int y, int d, int sum) {
    if (y % 3 == 0) {
        for (int i = m; i < 10; ++i) {
            int v = arr[i];
            v = v + 20;
            arr[i] = v;
            sum += 20;
        }
        sum += 20 - d;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_update(int *arr, int m, int y, int d, int sum)
{
    if (y % 3 == 0) {
        int i = m;
        int remaining = 10 - i;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
            v = __riscv_vadd_vx_i32m1(v, 20, vl);
            __riscv_vse32_v_i32m1((int32_t *)(arr + i), v, vl);
            i += (int)vl;
            remaining -= (int)vl;
        }

        int count = 10 - m;
        if (count > 0) {
            sum += count * 20;
        }
        sum += 20 - d;
    }
    return sum;
}
