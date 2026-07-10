/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1574
 * Dataset record id: teacher::codenet_38297c5c21f98c29_variant_a::grounded_direct_v1
 * sample_id: codenet_38297c5c21f98c29_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long count_strided_quadruple_sum(const int *arr, int length, int step, int target) {
    if (arr == 0 || length <= 0 || step <= 0) {
        return 0;
    }

    long long hits = 0;
    for (int i = 0; i < length; i += step) {
        const int *pi = arr + i;
        for (int j = i + step; j < length; j += step) {
            const int *pj = arr + j;
            int partial2 = *pi + *pj;
            for (int k = j + step; k < length; k += step) {
                const int *pk = arr + k;
                int partial3 = partial2 + *pk;
                for (int l = k + step; l < length; l += step) {
                    int sum = partial3 + arr[l];
                    hits += (sum == target);
                }
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_quadruple_sum(const int *arr, int length, int step, int target)
{
    if (arr == 0 || length <= 0 || step <= 0) {
        return 0;
    }

    long long hits = 0;
    long byte_stride = (long)step * (long)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vhits = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vone64 = __riscv_vmv_v_x_i64m2(1, vlmax);

    for (int i = 0; i < length; i += step) {
        const int pi = arr[i];
        for (int j = i + step; j < length; j += step) {
            int partial2 = pi + arr[j];
            for (int k = j + step; k < length; k += step) {
                int partial3 = partial2 + arr[k];

                int l = k + step;
                int remaining = (length - l + step - 1) / step;

                while (remaining >= (int)vlmax) {
                    vint32m1_t v = __riscv_vlse32_v_i32m1(arr + l, byte_stride, vlmax);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(v, partial3, vlmax);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vsum, target, vlmax);
                    vint64m2_t vcnt = __riscv_vmerge_vvm_i64m2(vzero64, vone64, m, vlmax);
                    vhits = __riscv_vadd_vv_i64m2(vhits, vcnt, vlmax);
                    l += step * (int)vlmax;
                    remaining -= (int)vlmax;
                }

                while (remaining > 0) {
                    hits += ((partial3 + arr[l]) == target);
                    l += step;
                    remaining--;
                }
            }
        }
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vreduced = __riscv_vredsum_vs_i64m2_i64m1(vhits, vinit, vlmax);
    int64_t out[1];
    __riscv_vse64_v_i64m1(out, vreduced, vl1);
    hits += (long long)out[0];

    return hits;
}
