/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0853
 * Dataset record id: teacher::codenet_146e4e7548475f71_simple_seed::grounded_direct_v1
 * sample_id: codenet_146e4e7548475f71_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void Init(long long n_, double initial_value_first, double initial_value_second,
          double *restrict node_first, double *restrict node_second,
          long long *restrict out_n) {
    long long n = 1;
    while (n < n_) n *= 2;

    if (out_n) *out_n = n;

    long long i = 0;
    long long total = 2 * n;
    while (i < total) {
        node_first[i] = initial_value_first;
        node_second[i] = initial_value_second;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Init(long long n_, double initial_value_first, double initial_value_second, double *restrict node_first, double *restrict node_second, long long *restrict out_n)
{
    long long n = 1;
    while (n < n_) n *= 2;

    if (out_n) *out_n = n;

    const long long total = 2 * n;
    long long i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(total - i));
        vfloat64m1_t vfirst = __riscv_vfmv_v_f_f64m1(initial_value_first, vl);
        vfloat64m1_t vsecond = __riscv_vfmv_v_f_f64m1(initial_value_second, vl);
        __riscv_vse64_v_f64m1(node_first + i, vfirst, vl);
        __riscv_vse64_v_f64m1(node_second + i, vsecond, vl);
        i += (long long)vl;
    }
}
