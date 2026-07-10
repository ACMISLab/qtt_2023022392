/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2645
 * Dataset record id: teacher::codenet_60c6c4315b093591_simple_seed::grounded_direct_v1
 * sample_id: codenet_60c6c4315b093591_simple_seed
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
int relax_grid_dist_once(const int *grid, int *dist, int rows, int cols, int target_idx) {
    int total = rows * cols;
    for (int i = cols; i < total; ++i) {
        if (grid[i] == 0 && dist[i] > dist[i - cols] + 1) {
            dist[i] = dist[i - cols] + 1;
        }
    }
    return dist[target_idx];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_grid_dist_once(const int *grid, int *dist, int rows, int cols, int target_idx)
{
    int total = rows * cols;
    for (int i = cols; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));

        const int32_t *gptr = (const int32_t *)(grid + i);
        int32_t *dptr = (int32_t *)(dist + i);
        const int32_t *uptr = (const int32_t *)(dist + (i - cols));

        vint32m1_t vg = __riscv_vle32_v_i32m1(gptr, vl);
        vint32m1_t vcur = __riscv_vle32_v_i32m1(dptr, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(__riscv_vle32_v_i32m1(uptr, vl), 1, vl);

        vbool32_t m_free = __riscv_vmseq_vx_i32m1_b32(vg, 0, vl);
        vbool32_t m_better = __riscv_vmslt_vv_i32m1_b32(vcand, vcur, vl);
        vbool32_t m_upd = __riscv_vmand_mm_b32(m_free, m_better, vl);

        __riscv_vse32_v_i32m1_m(m_upd, dptr, vcand, vl);

        i += (int)vl;
    }

    return dist[target_idx];
}
