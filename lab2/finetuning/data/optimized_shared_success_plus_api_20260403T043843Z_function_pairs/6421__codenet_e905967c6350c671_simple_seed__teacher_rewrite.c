/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6421
 * Dataset record id: teacher::codenet_e905967c6350c671_simple_seed::skeleton_first_v1
 * sample_id: codenet_e905967c6350c671_simple_seed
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
int solve(const int *restrict isPrime, int N) {
    int ret = 0;
    for (int i = N + 1; i <= 2 * N; ++i) {
        ret += (isPrime[i] != 0) ? 1 : 0;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *restrict isPrime, int N)
{
    int start = N + 1;
    int end = 2 * N;
    if (start > end) return 0;

    int ret_tail = 0;

    size_t len = (size_t)(end - start + 1);
    size_t vl = __riscv_vsetvl_e32m1(len);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

    int i = start;
    for (; i + (int)vl - 1 <= end; i += (int)vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(isPrime + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcnt, vl);
    }

    for (; i <= end; ++i) {
        ret_tail += (isPrime[i] != 0) ? 1 : 0;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int ret = __riscv_vmv_x_s_i32m1_i32(vsum);
    return ret + ret_tail;
}
