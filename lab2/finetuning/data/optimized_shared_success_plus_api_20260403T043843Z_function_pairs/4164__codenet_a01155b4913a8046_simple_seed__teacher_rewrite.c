/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4164
 * Dataset record id: teacher::codenet_a01155b4913a8046_simple_seed::grounded_direct_v1
 * sample_id: codenet_a01155b4913a8046_simple_seed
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
void compute_totals(const int *restrict taro, int t_size,
                    const int *restrict hanako, int h_size,
                    int *restrict t_total_out, int *restrict h_total_out) {
    int t_total = 0;
    int h_total = 0;

    for (int i = 0; i < t_size; ++i) {
        t_total += taro[i];
    }
    for (int i = 0; i < h_size; ++i) {
        h_total += hanako[i];
    }

    *t_total_out = t_total;
    *h_total_out = h_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_totals(const int *restrict taro, int t_size, const int *restrict hanako, int h_size, int *restrict t_total_out, int *restrict h_total_out)
{
    int t_total = 0;
    int h_total = 0;

    if (t_size > 0) {
        int i = 0;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)t_size);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (i < t_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(t_size - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(taro + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, red, (size_t)1);
        t_total = (int)sum;
    }

    if (h_size > 0) {
        int i = 0;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)h_size);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (i < h_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h_size - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(hanako + i), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        int32_t sum = 0;
        __riscv_vse32_v_i32m1(&sum, red, (size_t)1);
        h_total = (int)sum;
    }

    *t_total_out = t_total;
    *h_total_out = h_total;
}
