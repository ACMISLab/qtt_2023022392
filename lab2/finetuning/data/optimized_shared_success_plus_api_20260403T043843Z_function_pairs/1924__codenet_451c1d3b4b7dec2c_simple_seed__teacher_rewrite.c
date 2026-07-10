/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1924
 * Dataset record id: teacher::codenet_451c1d3b4b7dec2c_simple_seed::grounded_direct_v1
 * sample_id: codenet_451c1d3b4b7dec2c_simple_seed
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
int calc(const int *arr, int *out, int n, int L) {
    int i = 0;
    int count = 0;
    while (i < n) {
        int v = *(arr + i);
        int keep = v < L;
        *(out + i) = keep ? v : L;
        count += keep;
        ++i;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(const int *arr, int *out, int n, int L)
{
    if (n <= 0) return 0;

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

        vint32m1_t vout = __riscv_vmin_vx_i32m1(v, (int32_t)L, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);

        vbool32_t mkeep = __riscv_vmslt_vx_i32m1_b32(v, (int32_t)L, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone_if_keep = __riscv_vmerge_vxm_i32m1(vzero, 1, mkeep, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vone_if_keep, vl);

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t tmp = 0;
    __riscv_vse32_v_i32m1(&tmp, vsum, 1);
    return (int)tmp;
}
