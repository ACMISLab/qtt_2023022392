/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1189
 * Dataset record id: teacher::codenet_2a8271182930e904_simple_seed::grounded_direct_v1
 * sample_id: codenet_2a8271182930e904_simple_seed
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
int total_shortest_steps(const int *dist, int N) {
    int total_step = 0;
    for (int i = 1; i < N + 1; ++i) {
        total_step += dist[i];
    }
    return total_step;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int total_shortest_steps(const int *dist, int N)
{
    if (N <= 0) {
        return 0;
    }

    const int32_t *p = (const int32_t *)(dist + 1);
    size_t n = (size_t)N;

    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (n) {
        size_t vl = __riscv_vsetvl_e32m1(n);
        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        p += vl;
        n -= vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vred, 1);
    return (int)tmp[0];
}
