/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5287
 * Dataset record id: teacher::codenet_d2428759bf8e80dd_simple_seed::grounded_direct_v1
 * sample_id: codenet_d2428759bf8e80dd_simple_seed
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
void pick_south(int nx, int ny, int l, int *x_path, int *y_path) {
  for (int i = 0; i < l; ++i) {
    ny = ny - 1;
    x_path[i] = nx;
    y_path[i] = ny;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pick_south(int nx, int ny, int l, int *x_path, int *y_path)
{
    int i = 0;
    const int32_t nx32 = (int32_t)nx;
    const int32_t ny0 = (int32_t)ny;

    while (i < l) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));

        vint32m1_t vx = __riscv_vmv_v_x_i32m1(nx32, vl);
        __riscv_vse32_v_i32m1((int32_t *)x_path + i, vx, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vid_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vid);

        int32_t base = (int32_t)(ny0 - 1 - i);
        vint32m1_t vbase = __riscv_vmv_v_x_i32m1(base, vl);
        vint32m1_t vy = __riscv_vsub_vv_i32m1(vbase, vid_i32, vl);
        __riscv_vse32_v_i32m1((int32_t *)y_path + i, vy, vl);

        i += (int)vl;
    }
}
