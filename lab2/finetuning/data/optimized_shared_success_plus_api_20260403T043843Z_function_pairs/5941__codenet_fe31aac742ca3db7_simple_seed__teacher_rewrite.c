/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5941
 * Dataset record id: teacher::codenet_fe31aac742ca3db7_simple_seed::grounded_direct_v1
 * sample_id: codenet_fe31aac742ca3db7_simple_seed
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
void insert_cost_sorted(unsigned int *costs, unsigned int *size, unsigned int a_cost) {
    unsigned int i = 0;
    unsigned int j = *size;
    while (i < *size && costs[i] < a_cost) {
        i++;
    }
    while (j > i) {
        costs[j] = costs[j - 1];
        j--;
    }
    costs[i] = a_cost;
    (*size)++;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void insert_cost_sorted(unsigned int *costs, unsigned int *size, unsigned int a_cost)
{
    unsigned int i = 0;
    unsigned int n = *size;

    while (i < n && costs[i] < a_cost) {
        i++;
    }

    if (n > i) {
        int32_t *base = (int32_t *)(void *)costs;
        unsigned int k = n;
        while (k > i) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
            unsigned int src = k - (unsigned int)vl;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(base + src), vl);
            __riscv_vse32_v_i32m1(base + src + 1, v, vl);
            k = src;
        }
    }

    costs[i] = a_cost;
    *size = n + 1;
}
