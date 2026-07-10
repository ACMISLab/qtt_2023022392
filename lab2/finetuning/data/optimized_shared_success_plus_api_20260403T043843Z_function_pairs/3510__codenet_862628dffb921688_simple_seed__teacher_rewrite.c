/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3510
 * Dataset record id: teacher::codenet_862628dffb921688_simple_seed::grounded_direct_v1
 * sample_id: codenet_862628dffb921688_simple_seed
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
int grid_linear_distance(const int *grid, int cols, int sx, int sy, int ex, int ey) {
    int start = sx * cols + sy;
    int end = ex * cols + ey;
    int step = 1 - 2 * (start > end);
    int i;
    int free_count = 0;
    for (i = start; i != end; i += step) {
        free_count += (grid[i] == 0);
    }
    free_count += (grid[end] == 0);
    return free_count - 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_linear_distance(const int *grid, int cols, int sx, int sy, int ex, int ey)
{
    int start = sx * cols + sy;
    int end = ex * cols + ey;

    int lo = (start < end) ? start : end;
    int hi = (start < end) ? end : start;
    int len = hi - lo + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int idx = lo; idx <= hi;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(hi - idx + 1));
        vint32m1_t v = __riscv_vle32_v_i32m1(grid + idx, vl);
        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vcnt = __riscv_vmerge_vxm_i32m1(v0, 1, m_zero, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
        idx += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vlmax);
    int free_count = (int)__riscv_vmv_x_s_i32m1_i32(v_sum);

    return free_count - 1;
}
