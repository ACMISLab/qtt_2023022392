/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0802
 * Dataset record id: teacher::codenet_1127993fd0eccacc_simple_seed::grounded_direct_v1
 * sample_id: codenet_1127993fd0eccacc_simple_seed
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
int bfs(int sx, int sy, int gx, int gy, int *visited, int total_cells){
    int i;
    for (i = 0; i < total_cells; ++i) {
        visited[i] = 0;
    }
    return (sx == gx && sy == gy) ? 0 : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int sx, int sy, int gx, int gy, int *visited, int total_cells)
{
    int i = 0;
    while (i < total_cells) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total_cells - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)visited + i, vz, vl);
        i += (int)vl;
    }
    return (sx == gx && sy == gy) ? 0 : -1;
}
