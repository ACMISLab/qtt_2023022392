/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5516
 * Dataset record id: teacher::codenet_db215ac290de40af_simple_seed::grounded_direct_v1
 * sample_id: codenet_db215ac290de40af_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
_Bool jewel_map_is_empty(const int *restrict jewel_map, int height, int width)
{
    if (height <= 0 || width <= 0) {
        return 1;
    }

    _Bool empty = 1;
    long long total = (long long)height * (long long)width;
    for (long long i = 0; i < total; ++i) {
        empty = (_Bool)(empty & (jewel_map[i] == 0));
    }
    return empty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool jewel_map_is_empty(const int *restrict jewel_map, int height, int width)
{
    if (height <= 0 || width <= 0) {
        return 1;
    }

    size_t total = (size_t)height * (size_t)width;
    const int32_t *base = (const int32_t *)jewel_map;

    for (size_t i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m1(total - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        if (__riscv_vcpop_m_b32(m, vl) != 0) {
            return 0;
        }
        i += vl;
    }

    return 1;
}
