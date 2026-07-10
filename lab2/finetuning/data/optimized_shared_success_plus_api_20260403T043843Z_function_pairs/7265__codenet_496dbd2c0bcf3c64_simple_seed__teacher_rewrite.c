/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7265
 * Dataset record id: teacher::codenet_496dbd2c0bcf3c64_simple_seed::grounded_direct_v1
 * sample_id: codenet_496dbd2c0bcf3c64_simple_seed
 * split: test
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
int count_day_res(int y, int m, int target_d, const int *steps) {
    int d_max = (m % 2) ? 20 : 19;
    d_max = (y % 3 == 0) ? 20 : d_max;
    int res = 0;
    int target_res = -1;
    for (int d = 1; d <= d_max; ++d) {
        int step = steps[d - 1];
        int is_target = (d == target_d);
        res += step;
        target_res = is_target ? res : target_res;
    }
    return target_res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_day_res(int y, int m, int target_d, const int *steps)
{
    int d_max = (m % 2) ? 20 : 19;
    d_max = (y % 3 == 0) ? 20 : d_max;

    if ((unsigned)(target_d - 1) >= (unsigned)d_max) {
        return -1;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)d_max);
    const int32_t *src = (const int32_t *)(const void *)steps;
    vint32m1_t v = __riscv_vle32_v_i32m1(src, vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t t;
    t = __riscv_vslideup_vx_i32m1(vzero, v, 1, vl);
    v = __riscv_vadd_vv_i32m1(v, t, vl);
    t = __riscv_vslideup_vx_i32m1(vzero, v, 2, vl);
    v = __riscv_vadd_vv_i32m1(v, t, vl);
    t = __riscv_vslideup_vx_i32m1(vzero, v, 4, vl);
    v = __riscv_vadd_vv_i32m1(v, t, vl);
    t = __riscv_vslideup_vx_i32m1(vzero, v, 8, vl);
    v = __riscv_vadd_vv_i32m1(v, t, vl);
    t = __riscv_vslideup_vx_i32m1(vzero, v, 16, vl);
    v = __riscv_vadd_vv_i32m1(v, t, vl);

    int32_t ps[20];
    __riscv_vse32_v_i32m1(ps, v, vl);
    return (int)ps[target_d - 1];
}
