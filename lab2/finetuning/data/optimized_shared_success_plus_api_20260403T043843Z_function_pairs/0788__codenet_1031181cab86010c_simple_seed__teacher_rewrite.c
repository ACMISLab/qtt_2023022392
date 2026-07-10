/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0788
 * Dataset record id: teacher::codenet_1031181cab86010c_simple_seed::grounded_direct_v1
 * sample_id: codenet_1031181cab86010c_simple_seed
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
int init_distance_seed(int H, int W, int *D, int sa, int sb, int seed_pos[2]) {
    int total = H * W;
    for (int idx = 0; idx < total; ++idx) {
        D[idx] = 2147483647;
    }
    seed_pos[0] = sa;
    seed_pos[1] = sb;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_distance_seed(int H, int W, int *D, int sa, int sb, int seed_pos[2]) {
    int total = H * W;
    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - idx));
        vint32m8_t v = __riscv_vmv_v_x_i32m8(2147483647, vl);
        __riscv_vse32_v_i32m8((int32_t *)(D + idx), v, vl);
        idx += (int)vl;
    }
    seed_pos[0] = sa;
    seed_pos[1] = sb;
    return 1;
}
