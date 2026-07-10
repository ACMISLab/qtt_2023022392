/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4809
 * Dataset record id: teacher::codenet_bb8184d412b1c740_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb8184d412b1c740_simple_seed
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
int simple_seed(int value, int n, int dist, int *q_size, int *arr, int h) {
    int i;
    if (value == n + 1)
        return dist;

    while (*q_size > 0)
        --(*q_size);

    for (i = 0; i < h; ++i)
        arr[i] = 0;

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int value, int n, int dist, int *q_size, int *arr, int h)
{
    if (value == n + 1)
        return dist;

    if (*q_size > 0)
        *q_size = 0;

    if (h <= 0)
        return 0;

    size_t vl = __riscv_vsetvl_e32m8((size_t)h);
    vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);

    int i = 0;
    while (i + (int)vl <= h) {
        __riscv_vse32_v_i32m8(arr + i, vz, vl);
        i += (int)vl;
    }
    if (i < h) {
        size_t vlt = __riscv_vsetvl_e32m8((size_t)(h - i));
        vz = __riscv_vmv_v_x_i32m8(0, vlt);
        __riscv_vse32_v_i32m8(arr + i, vz, vlt);
    }

    return 0;
}
