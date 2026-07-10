/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2892
 * Dataset record id: teacher::codenet_6a751162c8fdc8ef_variant_a::grounded_direct_v1
 * sample_id: codenet_6a751162c8fdc8ef_variant_a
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
int count_sum_after_rev_limit(const int *rev_queue, const int *sum_queue, int q_len, int n, int s) {
    int front = 0;
    int count = 0;
    while (front < q_len) {
        int now_rev = rev_queue[front];
        if (now_rev == n) {
            while (front < q_len) {
                if (sum_queue[front] == s) {
                    count++;
                }
                front++;
            }
            break;
        }
        front++;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_sum_after_rev_limit(const int *rev_queue, const int *sum_queue, int q_len, int n, int s)
{
    int front = 0;
    while (front < q_len && rev_queue[front] != n) {
        front++;
    }
    if (front >= q_len) {
        return 0;
    }

    int remaining = q_len - front;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = front;
    for (; i + (int)vlmax <= q_len; i += (int)vlmax) {
        vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(sum_queue + i), vlmax);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, s, vlmax);
        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vinc, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int count = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < q_len; ++i) {
        if (sum_queue[i] == s) {
            count++;
        }
    }

    return count;
}
