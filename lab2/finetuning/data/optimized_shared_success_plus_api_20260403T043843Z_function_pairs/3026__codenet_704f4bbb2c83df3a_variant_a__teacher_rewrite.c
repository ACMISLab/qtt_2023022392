/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3026
 * Dataset record id: teacher::codenet_704f4bbb2c83df3a_variant_a::grounded_direct_v1
 * sample_id: codenet_704f4bbb2c83df3a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int mySet(int *arr, int n, int d){
    int hits = 0;
    for (int i = 0; i < n; i++) {
        int idx = (i + d) % n;
        if (arr[idx] < 3) {
            arr[idx] = arr[idx] + 1;
        } else if (arr[idx] == 3) {
            hits += 1;
            arr[idx] = arr[idx] + d;
        }
    }
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mySet(int *arr, int n, int d)
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vhit_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        size_t vl = vlmax;
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

        vbool32_t m_lt3 = __riscv_vmslt_vx_i32m1_b32(v, 3, vl);
        vbool32_t m_eq3 = __riscv_vmseq_vx_i32m1_b32(v, 3, vl);

        vint32m1_t vout = __riscv_vadd_vx_i32m1_m(m_lt3, v, 1, vl);
        vout = __riscv_vadd_vx_i32m1_m(m_eq3, vout, d, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), vout, vl);

        vint32m1_t vhit = __riscv_vadd_vx_i32m1_m(m_eq3, vzero, 1, vl);
        vhit_acc = __riscv_vadd_vv_i32m1(vhit_acc, vhit, vl);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vhit_acc, vzero, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t hits = 0;
    __riscv_vse32_v_i32m1(&hits, vred, vl1);

    for (; i < n; ++i) {
        int x = arr[i];
        if (x < 3) {
            arr[i] = x + 1;
        } else if (x == 3) {
            hits += 1;
            arr[i] = x + d;
        }
    }

    return (int)hits;
}
