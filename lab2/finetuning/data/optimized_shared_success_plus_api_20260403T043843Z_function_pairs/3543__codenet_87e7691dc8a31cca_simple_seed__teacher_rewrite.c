/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3543
 * Dataset record id: teacher::codenet_87e7691dc8a31cca_simple_seed::grounded_direct_v1
 * sample_id: codenet_87e7691dc8a31cca_simple_seed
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
void initialize_visited(const int *map, int *visited, int w, int h, int inf) {
    int total = w * h;
    for (int i = 0; i < total; ++i) {
        if (map[i] == 0) {
            visited[i] = -1;
        } else {
            visited[i] = inf;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void initialize_visited(const int *map, int *visited, int w, int h, int inf)
{
    int total = w * h;
    if (total <= 0) return;
    int i = 0;

    const int32_t *map32 = (const int32_t *)(const void *)map;
    int32_t *vis32 = (int32_t *)(void *)visited;

    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vmap = __riscv_vle32_v_i32m1(map32 + i, vl);
        vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vmap, 0, vl);

        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vinf, (int32_t)-1, mzero, vl);

        __riscv_vse32_v_i32m1(vis32 + i, vout, vl);
        i += (int)vl;
    }
}
