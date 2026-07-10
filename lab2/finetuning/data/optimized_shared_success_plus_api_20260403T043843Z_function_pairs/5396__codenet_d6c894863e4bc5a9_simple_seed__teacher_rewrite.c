/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5396
 * Dataset record id: teacher::codenet_d6c894863e4bc5a9_simple_seed::grounded_direct_v1
 * sample_id: codenet_d6c894863e4bc5a9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void init_state(int dis[51], int vis[51]) {
    for (int i = 0; i <= 50; ++i) {
        dis[i] = 0x3f3f3f3f;
        vis[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_state(int dis[51], int vis[51])
{
    const int inf = 0x3f3f3f3f;
    for (int i = 0; i < 51; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(51 - i));
        vint32m8_t vdis = __riscv_vmv_v_x_i32m8(inf, vl);
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(dis + i, vdis, vl);
        __riscv_vse32_v_i32m8(vis + i, vzero, vl);
        i += (int)vl;
    }
}
