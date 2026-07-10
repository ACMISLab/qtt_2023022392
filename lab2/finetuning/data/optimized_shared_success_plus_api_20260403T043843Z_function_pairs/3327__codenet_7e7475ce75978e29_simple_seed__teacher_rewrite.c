/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3327
 * Dataset record id: teacher::codenet_7e7475ce75978e29_simple_seed::grounded_direct_v1
 * sample_id: codenet_7e7475ce75978e29_simple_seed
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
int lookup_memo_value(int n, const int *table, int max_n, int *memo)
{
    if (n == 0) return 0;
    if (memo[n]) return memo[n];
    int found = 0;
    for (int i = max_n - 1; i >= 0; --i) {
        found |= (table[i] == n);
    }
    memo[n] = found;
    return memo[n];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int lookup_memo_value(int n, const int *table, int max_n, int *memo)
{
    if (n == 0) return 0;
    if (memo[n]) return memo[n];

    int found = 0;
    for (int i = 0; i < max_n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_n - i));
        vint32m1_t vt = __riscv_vle32_v_i32m1(table + i, vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vt, n, vl);
        if (__riscv_vcpop_m_b32(meq, vl)) {
            found = 1;
            break;
        }
        i += (int)vl;
    }

    memo[n] = found;
    return memo[n];
}
