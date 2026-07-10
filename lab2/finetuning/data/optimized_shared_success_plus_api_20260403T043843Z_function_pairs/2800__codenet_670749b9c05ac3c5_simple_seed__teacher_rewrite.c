/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2800
 * Dataset record id: teacher::codenet_670749b9c05ac3c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_670749b9c05ac3c5_simple_seed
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
int replace_int_inplace(int *arr, int n, int from, int to) {
    int i = 0;
    int replaced = 0;
    while (i < n) {
        int v = arr[i];
        int m = (v == from);
        arr[i] = m ? to : v;
        replaced += m;
        ++i;
    }
    return replaced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int replace_int_inplace(int *arr, int n, int from, int to)
{
    if (n <= 0) {
        return 0;
    }

    int i = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)from, vl);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(v, (int32_t)to, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), vout, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vincr = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        vcount = __riscv_vadd_vv_i32m1(vcount, vincr, vl);

        i += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcount, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t replaced32 = 0;
    __riscv_vse32_v_i32m1(&replaced32, vsum, __riscv_vsetvl_e32m1(1));
    return (int)replaced32;
}
