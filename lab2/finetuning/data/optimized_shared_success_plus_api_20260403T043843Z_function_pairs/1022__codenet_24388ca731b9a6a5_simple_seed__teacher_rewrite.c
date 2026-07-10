/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1022
 * Dataset record id: teacher::codenet_24388ca731b9a6a5_simple_seed::grounded_direct_v1
 * sample_id: codenet_24388ca731b9a6a5_simple_seed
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
int update_points(const int *point_t, int point_t_size, int *point, int point_capacity, int *point_size, int *step)
{
    *point_size = 0;
    for (int i = 0; i < point_t_size && i < point_capacity; ++i)
    {
        point[i] = point_t[i];
        ++(*point_size);
    }
    ++(*step);
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_points(const int *point_t, int point_t_size, int *point, int point_capacity, int *point_size, int *step)
{
    *point_size = 0;

    int n = point_t_size;
    if (n > point_capacity) n = point_capacity;
    if (n < 0) n = 0;

    const int32_t *src = (const int32_t *)(const void *)point_t;
    int32_t *dst = (int32_t *)(void *)point;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vle32_v_i32m8(src + i, vl);
        __riscv_vse32_v_i32m8(dst + i, v, vl);
        i += (int)vl;
    }

    *point_size = n;
    ++(*step);
    return 0;
}
