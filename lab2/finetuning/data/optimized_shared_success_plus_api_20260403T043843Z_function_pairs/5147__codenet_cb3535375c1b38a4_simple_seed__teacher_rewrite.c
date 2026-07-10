/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5147
 * Dataset record id: teacher::codenet_cb3535375c1b38a4_simple_seed::grounded_direct_v1
 * sample_id: codenet_cb3535375c1b38a4_simple_seed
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
int init_bfs_state(int n, int m, int *d, int sx, int sy, int q[2]) {
    int total = n * m;
    for (int i = 0; i < total; ++i) {
        d[i] = 0x7fffffff;
    }
    d[sx * m + sy] = 0;
    q[0] = sx;
    q[1] = sy;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_bfs_state(int n, int m, int *d, int sx, int sy, int q[2])
{
    int total = n * m;
    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)0x7fffffff, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + i), v, vl);
        i += (int)vl;
    }

    d[sx * m + sy] = 0;
    q[0] = sx;
    q[1] = sy;
    return 1;
}
