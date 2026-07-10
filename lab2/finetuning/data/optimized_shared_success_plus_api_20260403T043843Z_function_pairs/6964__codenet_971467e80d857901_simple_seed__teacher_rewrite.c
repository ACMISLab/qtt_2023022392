/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6964
 * Dataset record id: teacher::codenet_971467e80d857901_simple_seed::grounded_direct_v1
 * sample_id: codenet_971467e80d857901_simple_seed
 * split: val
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
int score_chain(const int *chain, int n, int idx) {
    int p = idx - 1;
    int q = idx + 1;
    int c = 1;
    int res = 0;

    while (p >= 0 && chain[p] == chain[idx]) {
        p--;
        c++;
    }
    while (q < n && chain[q] == chain[idx]) {
        q++;
        c++;
    }
    while (c >= 4) {
        res += c;
        c -= 4;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_chain(const int *chain, int n, int idx)
{
    int p = idx - 1;
    int q = idx + 1;
    int c = 1;
    int res = 0;

    const int32_t target = (int32_t)chain[idx];
    const int32_t *chain32 = (const int32_t *)chain;

    while (p >= 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)p + 1);
        vint32m1_t v = __riscv_vlse32_v_i32m1(chain32 + p, (ptrdiff_t)-4, vl);
        vbool32_t neq = __riscv_vmsne_vx_i32m1_b32(v, target, vl);
        long first_mismatch = __riscv_vfirst_m_b32(neq, vl);
        if (first_mismatch < 0) {
            int step = (int)vl;
            p -= step;
            c += step;
        } else {
            int step = (int)first_mismatch;
            p -= step;
            c += step;
            break;
        }
    }

    while (q < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - q));
        vint32m1_t v = __riscv_vle32_v_i32m1(chain32 + q, vl);
        vbool32_t neq = __riscv_vmsne_vx_i32m1_b32(v, target, vl);
        long first_mismatch = __riscv_vfirst_m_b32(neq, vl);
        if (first_mismatch < 0) {
            int step = (int)vl;
            q += step;
            c += step;
        } else {
            int step = (int)first_mismatch;
            q += step;
            c += step;
            break;
        }
    }

    while (c >= 4) {
        res += c;
        c -= 4;
    }

    return res;
}
