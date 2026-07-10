/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4296
 * Dataset record id: teacher::codenet_a4cbfcc4d091938b_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4cbfcc4d091938b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int best_column_value_count(const int *grid, int rows, int cols, int col) {
    int ones = 0;
    for (int r = 0; r < rows; r++) {
        ones += grid[r * cols + col] != 0;
    }
    return (ones * 2 >= rows) ? ones : (rows - ones);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int best_column_value_count(const int *grid, int rows, int cols, int col) {
    if (rows <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)rows);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int r = 0;
    while (r < rows) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r));
        const int32_t *base = (const int32_t *)(grid + (long long)r * cols + col);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vcnt = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
        r += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int ones = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return (ones * 2 >= rows) ? ones : (rows - ones);
}
