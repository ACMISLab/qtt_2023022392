/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1325
 * Dataset record id: teacher::codenet_2f63d9449eb51741_simple_seed::grounded_direct_v1
 * sample_id: codenet_2f63d9449eb51741_simple_seed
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
void fill_path(char d, int l, int nx, int ny, int *xs, int *ys) {
    int dx = 0;
    int dy = 0;
    if (d == 'E') {
        dx = 1;
    } else if (d == 'W') {
        dx = -1;
    } else if (d == 'N') {
        dy = 1;
    } else if (d == 'S') {
        dy = -1;
    }
    for (int i = 0; i < l; ++i) {
        xs[i] = nx + (i + 1) * dx;
        ys[i] = ny + (i + 1) * dy;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_path(char d, int l, int nx, int ny, int *xs, int *ys)
{
    int32_t dx = 0;
    int32_t dy = 0;
    if (d == 'E') {
        dx = 1;
    } else if (d == 'W') {
        dx = -1;
    } else if (d == 'N') {
        dy = 1;
    } else if (d == 'S') {
        dy = -1;
    }

    int i = 0;
    while (i < l) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));
        vint32m1_t vidx = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(__riscv_vid_v_u32m1(vl)), (int32_t)(i + 1), vl);

        vint32m1_t vxs = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(vidx, dx, vl), (int32_t)nx, vl);
        vint32m1_t vys = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(vidx, dy, vl), (int32_t)ny, vl);

        __riscv_vse32_v_i32m1((int32_t *)(xs + i), vxs, vl);
        __riscv_vse32_v_i32m1((int32_t *)(ys + i), vys, vl);

        i += (int)vl;
    }
}
