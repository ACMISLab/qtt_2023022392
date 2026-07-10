/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3035
 * Dataset record id: teacher::codenet_70e7b5119c5b0c6a_simple_seed::grounded_direct_v1
 * sample_id: codenet_70e7b5119c5b0c6a_simple_seed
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
void init(int *nowx, int *nowy, int *grid) {
    *nowx = 10;
    *nowy = 10;
    for (int i = 0; i < 441; ++i) {
        grid[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int *nowx, int *nowy, int *grid)
{
    *nowx = 10;
    *nowy = 10;

    int i = 0;
    const int n = 441;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(grid + i), vz, vl);
        i += (int)vl;
    }
}
