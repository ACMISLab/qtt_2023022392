/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2682
 * Dataset record id: teacher::codenet_629b0634255b4974_simple_seed::grounded_direct_v1
 * sample_id: codenet_629b0634255b4974_simple_seed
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
int relax_row_sum(int n, int p, const int path[n][n], int d[n], int max_n) {
    int mind;
    do {
        mind = max_n;
        int k = 0;
        while (k < n) {
            int cand = d[p] + path[p][k];
            if (cand < d[k]) {
                d[k] = d[p] + path[p][k];
                mind = cand;
            }
            k++;
        }
    } while (mind != max_n);

    int sum = 0;
    int i = 0;
    while (i < n) {
        sum += d[i];
        i++;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_row_sum(int n, int p, const int path[n][n], int d[n], int max_n)
{
    int mind;
    do {
        mind = max_n;
        int k = 0;
        while (k < n) {
            int cand = d[p] + path[p][k];
            if (cand < d[k]) {
                d[k] = cand;
                mind = cand;
            }
            k++;
        }
    } while (mind != max_n);

    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(const void *)(d + i), vl);
        vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t sum;
    __riscv_vse32_v_i32m1(&sum, red, (size_t)1);
    return (int)sum;
}
