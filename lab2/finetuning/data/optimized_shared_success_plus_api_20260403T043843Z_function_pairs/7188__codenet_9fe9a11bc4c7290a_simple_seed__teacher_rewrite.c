/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7188
 * Dataset record id: teacher::codenet_9fe9a11bc4c7290a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9fe9a11bc4c7290a_simple_seed
 * split: val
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
int mark_reached_or_get_distance(int done, int size, int x, int y, int *dis, int *reached) {
    int idx = x * size + y;
    if (done) {
        return dis[idx];
    }
    for (int i = 0; i < size * size; i++) {
        reached[i] = 0;
    }
    reached[idx] = 1;
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_reached_or_get_distance(int done, int size, int x, int y, int *dis, int *reached)
{
    int idx = x * size + y;
    if (done) {
        return dis[idx];
    }

    int n = size * size;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)reached + i, vz, vl);
        i += (int)vl;
    }

    reached[idx] = 1;
    return -1;
}
