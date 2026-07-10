/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0914
 * Dataset record id: teacher::codenet_1b6a3b4741792073_simple_seed::grounded_direct_v1
 * sample_id: codenet_1b6a3b4741792073_simple_seed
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
int distribute_until_empty(int *temoto, int n, int p, int ishi_all) {
    int hit = -1;
    for (int i = 0; i < n; ++i) {
        int add = p > 0;
        int value = temoto[i] + add;
        temoto[i] = value;
        p -= add;
        hit = (hit < 0 && p == 0 && value == ishi_all) ? i : hit;
    }
    return hit;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int distribute_until_empty(int *temoto, int n, int p, int ishi_all)
{
    if (n <= 0) {
        return -1;
    }

    if (p < 0) {
        return -1;
    }

    int k = (p > 0) ? ((p < n) ? p : n) : 0;

    int i = 0;
    while (i < k) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(temoto + i), vl);
        v = __riscv_vadd_vx_i32m1(v, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(temoto + i), v, vl);
        i += (int)vl;
    }

    if (p > n) {
        return -1;
    }

    int start = (p == 0) ? 0 : (p - 1);
    i = start;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(temoto + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, ishi_all, vl);
        long pos = __riscv_vfirst_m_b32(m, vl);
        if (pos >= 0) {
            return i + (int)pos;
        }
        i += (int)vl;
    }

    return -1;
}
