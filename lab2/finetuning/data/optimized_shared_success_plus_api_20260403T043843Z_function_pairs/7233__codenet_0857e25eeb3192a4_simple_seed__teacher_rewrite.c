/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7233
 * Dataset record id: teacher::codenet_0857e25eeb3192a4_simple_seed::grounded_direct_v1
 * sample_id: codenet_0857e25eeb3192a4_simple_seed
 * split: test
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
int maze_distance_seed(const char *maze, int *d, int n, int goal) {
    int i = 0;
    while (i < n) {
        d[i] = (maze[i] == 'X') ? -1 : 0;
        ++i;
    }
    return d[goal];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maze_distance_seed(const char *maze, int *d, int n, int goal)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));

        vl = __riscv_vsetvl_e8m1(vl);
        vint8m1_t vch = __riscv_vle8_v_i8m1((const int8_t *)(maze + i), vl);
        vbool8_t mx = __riscv_vmseq_vx_i8m1_b8(vch, (int8_t)'X', vl);

        __riscv_vsetvl_e32m4(vl);
        vint32m4_t v0 = __riscv_vmv_v_x_i32m4(0, vl);
        vint32m4_t vres = __riscv_vmerge_vxm_i32m4(v0, -1, mx, vl);
        __riscv_vse32_v_i32m4((int32_t *)(d + i), vres, vl);

        i += (int)vl;
    }

    return d[goal];
}
