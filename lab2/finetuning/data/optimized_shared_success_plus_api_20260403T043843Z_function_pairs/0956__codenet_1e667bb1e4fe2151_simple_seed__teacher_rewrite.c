/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0956
 * Dataset record id: teacher::codenet_1e667bb1e4fe2151_simple_seed::grounded_direct_v1
 * sample_id: codenet_1e667bb1e4fe2151_simple_seed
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
void sum_rows(int V, const int *d, int *res) {
    for (int i = 0; i < V; i++) {
        int s = 0;
        for (int j = 0; j < V; j++) {
            s += d[i * V + j];
        }
        res[i] = s;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sum_rows(int V, const int *d, int *res)
{
    for (int i = 0; i < V; i++) {
        const int32_t *row = (const int32_t *)(d + i * V);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)V);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int j = 0; j < V; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(V - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(row + j, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            j += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

        int32_t s = 0;
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&s, red, vl1);
        res[i] = (int)s;
    }
}
