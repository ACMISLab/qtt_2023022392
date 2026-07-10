/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2164
 * Dataset record id: teacher::codenet_4e6eaa3277a1e8b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e6eaa3277a1e8b3_simple_seed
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
int count_same_neighbors(const int *chain, int n, int idx) {
    int p = idx - 1;
    int q = idx + 1;
    int res = 0;
    while (p >= 0 && chain[p] == chain[idx]) {
        p--;
        res++;
    }
    while (q < n && chain[q] == chain[idx]) {
        q++;
        res++;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_same_neighbors(const int *chain, int n, int idx)
{
    const int32_t target = (int32_t)chain[idx];
    const int32_t *base32 = (const int32_t *)chain;
    int res = 0;

    int p = idx - 1;
    while (p >= 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(p + 1));
        vint32m1_t v = __riscv_vlse32_v_i32m1(base32 + p, -4, vl);
        vbool32_t mm = __riscv_vmsne_vx_i32m1_b32(v, target, vl);
        long first_mismatch = __riscv_vfirst_m_b32(mm, vl);
        if (first_mismatch < 0) {
            res += (int)vl;
            p -= (int)vl;
        } else {
            res += (int)first_mismatch;
            break;
        }
    }

    int q = idx + 1;
    while (q < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - q));
        vint32m1_t v = __riscv_vle32_v_i32m1(base32 + q, vl);
        vbool32_t mm = __riscv_vmsne_vx_i32m1_b32(v, target, vl);
        long first_mismatch = __riscv_vfirst_m_b32(mm, vl);
        if (first_mismatch < 0) {
            res += (int)vl;
            q += (int)vl;
        } else {
            res += (int)first_mismatch;
            break;
        }
    }

    return res;
}
