/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2521
 * Dataset record id: teacher::codenet_5afd0fbd1ccfa4ef_variant_a::grounded_direct_v1
 * sample_id: codenet_5afd0fbd1ccfa4ef_variant_a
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
int reduce_strided_candidates(const int *values, int *active, int *prefix_count, int n, int threshold)
{
    int i, j;
    int sum = 0;

    if (n <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        active[i] = (values[i] >= threshold) ? 1 : 0;
    }

    prefix_count[0] = active[0];
    for (i = 1; i < n; ++i) {
        if (active[i]) {
            prefix_count[i] = prefix_count[i - 1] + 1;
            for (j = i + i; j < n; j += i) {
                if (values[j] <= values[i]) {
                    active[j] = 0;
                }
            }
        } else {
            prefix_count[i] = prefix_count[i - 1];
        }
    }

    for (i = 0; i < n; ++i) {
        if (active[i]) {
            sum += values[i];
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_candidates(const int *values, int *active, int *prefix_count, int n, int threshold)
{
    int i, j;
    int sum = 0;

    if (n <= 0) {
        return 0;
    }

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        vbool32_t m = __riscv_vmsge_vx_i32m1_b32(vvals, threshold, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vact = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(active + i), vact, vl);
        i += (int)vl;
    }

    prefix_count[0] = active[0];
    for (i = 1; i < n; ++i) {
        if (active[i]) {
            prefix_count[i] = prefix_count[i - 1] + 1;
            for (j = i + i; j < n; j += i) {
                if (values[j] <= values[i]) {
                    active[j] = 0;
                }
            }
        } else {
            prefix_count[i] = prefix_count[i - 1];
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);
        vint32m1_t vact = __riscv_vle32_v_i32m1((const int32_t *)(active + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vact, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vvals, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    sum = __riscv_vmv_x_s_i32m1_i32(red);

    return sum;
}
