/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5945
 * Dataset record id: teacher::codenet_fe9182d95a74ff80_simple_seed::grounded_direct_v1
 * sample_id: codenet_fe9182d95a74ff80_simple_seed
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
void row_sum(int V, const int *d, int *res) {
    for (int i = 0; i < V; ++i) {
        res[i] = 0;
        for (int j = 0; j < V; ++j) {
            res[i] += d[i * V + j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void row_sum(int V, const int *d, int *res)
{
    if (V <= 0) return;

    const int32_t *d32 = (const int32_t *)d;
    int32_t *res32 = (int32_t *)res;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    for (int i = 0; i < V; ++i) {
        const int32_t *row = d32 + (size_t)i * (size_t)V;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int j = 0;
        for (; j + (int)vlmax <= V; j += (int)vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(row + j, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }
        if (j < V) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(V - j));
            vint32m1_t v = __riscv_vle32_v_i32m1(row + j, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t sum;
        __riscv_vse32_v_i32m1(&sum, vred, 1);
        res32[i] = sum;
    }
}
