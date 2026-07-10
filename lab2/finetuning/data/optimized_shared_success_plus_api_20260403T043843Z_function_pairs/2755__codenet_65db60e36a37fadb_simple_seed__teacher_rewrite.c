/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2755
 * Dataset record id: teacher::codenet_65db60e36a37fadb_simple_seed::grounded_direct_v1
 * sample_id: codenet_65db60e36a37fadb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int update_if_less_and_count(int *arr, const int *ref, int n)
{
    int i = 0;
    int count = 0;
    while (i < n) {
        int a = arr[i];
        int b = ref[i];
        int lt = a < b;
        arr[i] = lt ? b : a;
        count += lt;
        ++i;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_if_less_and_count(int *arr, const int *ref, int n)
{
    int i = 0;
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(ref + i), vl);

        vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(va, vb, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(va, vb, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), vmax, vl);

        vcount = __riscv_vadd_vx_i32m1_m(mlt, vcount, 1, vl);

        i += (int)vl;
    }

    size_t vlred = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlred);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcount, vinit, vlred);

    int32_t sum_scalar;
    __riscv_vse32_v_i32m1(&sum_scalar, vsum, (size_t)1);
    return (int)sum_scalar;
}
