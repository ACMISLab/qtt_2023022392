/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5848
 * Dataset record id: teacher::codenet_f561aa0061a76f84_simple_seed::grounded_direct_v1
 * sample_id: codenet_f561aa0061a76f84_simple_seed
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
int find_step(const int *restrict b, int l, int n1,
              int *restrict a, int *restrict j, int *restrict ans) {
    int n2 = 0;
    for (int i = l; i >= 1; --i) {
        n2 = n2 * 10 + b[i];
    }

    int new_j = *j + 1;
    a[new_j] = n2 - n1;
    *j = new_j;

    int hit = 0;
    for (int i = 0; i < new_j; ++i) {
        hit |= (a[i] == a[new_j]);
    }

    *ans = hit ? a[new_j] : *ans;
    return hit;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_step(const int *restrict b, int l, int n1, int *restrict a, int *restrict j, int *restrict ans)
{
    int n2 = 0;
    for (int i = l; i >= 1; --i) {
        n2 = n2 * 10 + b[i];
    }

    int new_j = *j + 1;
    int new_val = n2 - n1;
    a[new_j] = new_val;
    *j = new_j;

    int hit = 0;
    for (int idx = 0; idx < new_j; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(new_j - idx));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + idx), vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(va, (int32_t)new_val, vl);
        if (__riscv_vcpop_m_b32(meq, vl) != 0) {
            hit = 1;
            break;
        }
        idx += (int)vl;
    }

    *ans = hit ? new_val : *ans;
    return hit;
}
