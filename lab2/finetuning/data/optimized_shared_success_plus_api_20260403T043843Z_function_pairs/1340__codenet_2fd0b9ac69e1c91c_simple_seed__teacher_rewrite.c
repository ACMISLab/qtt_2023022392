/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1340
 * Dataset record id: teacher::codenet_2fd0b9ac69e1c91c_simple_seed::grounded_direct_v1
 * sample_id: codenet_2fd0b9ac69e1c91c_simple_seed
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
void reset(int y, int x, int *q, int *q_size, int *dist) {
    int i;
    while (*q_size > 0) {
        q[--(*q_size)] = 0;
    }
    for (i = 0; i < 1001; i++) {
        dist[i] = -1;
    }
    dist[y] = x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reset(int y, int x, int *q, int *q_size, int *dist)
{
    int n = *q_size;
    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            __riscv_vse32_v_i32m1((int32_t *)q + i, vz, vl);
            i += (int)vl;
        }
        *q_size = 0;
    }

    {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)1001);
        vint32m1_t vm1 = __riscv_vmv_v_x_i32m1(-1, vlmax);
        int i = 0;
        while (i < 1001) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(1001 - i));
            __riscv_vse32_v_i32m1((int32_t *)dist + i, vm1, vl);
            i += (int)vl;
        }
    }

    dist[y] = x;
}
