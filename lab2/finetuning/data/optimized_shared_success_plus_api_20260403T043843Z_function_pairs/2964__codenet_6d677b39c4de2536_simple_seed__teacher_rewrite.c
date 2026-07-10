/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2964
 * Dataset record id: teacher::codenet_6d677b39c4de2536_simple_seed::grounded_direct_v1
 * sample_id: codenet_6d677b39c4de2536_simple_seed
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
int bfs(int t, int w, int h, int *d, const int *v, int *que) {
    int n = w * h;
    for (int i = 0; i < n; ++i) {
        d[i] = 1000000000;
    }
    que[0] = v[t];
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int t, int w, int h, int *d, const int *v, int *que)
{
    int n = w * h;
    if (n > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vint32m1_t x = __riscv_vmv_v_x_i32m1((int32_t)1000000000, vlmax);

        for (int i = 0; i < n; i += (int)vlmax) {
            const size_t rem = (size_t)(n - i);
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            __riscv_vse32_v_i32m1_m(m, (int32_t *)(d + i), x, vlmax);
        }
    }
    que[0] = v[t];
    return 1;
}
