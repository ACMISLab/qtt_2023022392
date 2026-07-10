/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5862
 * Dataset record id: teacher::codenet_f6c2fd35a54a0e9d_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6c2fd35a54a0e9d_simple_seed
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
int erase_block_sum(int *arr, int n) {
    int result = 0;
    int i = 0;
    while (i < n) {
        int in_turn = arr[i];
        int erased = in_turn > 0;
        result += erased * in_turn;
        arr[i] = erased ? 0 : in_turn;
        i++;
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int erase_block_sum(int *arr, int n)
{
    int tail_sum = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    int n_vec = (int)((vlmax != 0) ? ((size_t)n / vlmax) * vlmax : 0);
    for (; i < n_vec; i += (int)vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vlmax);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vlmax);

        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, v, m_pos, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);

        vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(v, vzero, m_pos, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), vnew, vlmax);
    }

    for (; i < n; ++i) {
        int x = arr[i];
        if (x > 0) {
            tail_sum += x;
            arr[i] = 0;
        }
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t out;
    __riscv_vse32_v_i32m1(&out, vsum, 1);
    return (int)out + tail_sum;
}
