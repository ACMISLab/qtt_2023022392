/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2437
 * Dataset record id: teacher::codenet_585239150b939833_simple_seed::grounded_direct_v1
 * sample_id: codenet_585239150b939833_simple_seed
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
int adjust_by_cube_bound(int e, int *arr, int n)
{
    int x = 0;
    int y = 0;
    int z = 0;
    while (z * z * z < e) {
        ++z;
    }
    int zbuf = z;
    if (z * z * z > e) {
        zbuf = z - 1;
    }
    while (x < n) {
        y = arr[x];
        arr[x] = y + zbuf;
        ++x;
    }
    return zbuf;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int adjust_by_cube_bound(int e, int *arr, int n)
{
    int z = 0;
    int64_t e64 = (int64_t)e;

    while ((int64_t)z * (int64_t)z * (int64_t)z < e64) {
        ++z;
    }

    int zbuf = z;
    if ((int64_t)z * (int64_t)z * (int64_t)z > e64) {
        zbuf = z - 1;
    }

    int32_t add = (int32_t)zbuf;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(arr + i), vl);
        v = __riscv_vadd_vx_i32m4(v, add, vl);
        __riscv_vse32_v_i32m4((int32_t *)(arr + i), v, vl);
        i += (int)vl;
    }

    return zbuf;
}
