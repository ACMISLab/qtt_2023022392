/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1816
 * Dataset record id: teacher::codenet_41473421ae3119f0_simple_seed::grounded_direct_v1
 * sample_id: codenet_41473421ae3119f0_simple_seed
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
void walk(int *tile, int cols, int x, int y) {
    int center = x * cols + y;
    tile[center] = 1;
    for (int i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        int idx = nx * cols + ny;
        if (tile[idx] == 0) {
            tile[idx] = 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void walk(int *tile, int cols, int x, int y)
{
    int center = x * cols + y;
    tile[center] = 1;

    {
        int *basep = tile + center - 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)3);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)basep, vl);
        vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vupd = __riscv_vmerge_vxm_i32m1(v, 1, mz, vl);
        __riscv_vse32_v_i32m1((int32_t *)basep, vupd, vl);
    }

    {
        int idx = center + cols;
        if (tile[idx] == 0) tile[idx] = 1;
    }
    {
        int idx = center - cols;
        if (tile[idx] == 0) tile[idx] = 1;
    }
}
