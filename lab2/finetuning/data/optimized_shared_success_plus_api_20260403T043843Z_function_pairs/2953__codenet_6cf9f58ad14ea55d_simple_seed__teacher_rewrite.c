/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2953
 * Dataset record id: teacher::codenet_6cf9f58ad14ea55d_simple_seed::grounded_direct_v1
 * sample_id: codenet_6cf9f58ad14ea55d_simple_seed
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
int extend_same_chain(const int *chain, int n, int p, int q, int res) {
    int c = 0;
    if (p < 0 || q < 0 || p >= n || q >= n) return res;
    if (chain[q] == chain[p] && chain[p] == -1) return res;

    int org = chain[p];
    while (p >= 0 && chain[p] == org) {
        p--;
        c++;
    }
    while (q < n && chain[q] == org) {
        q++;
        c++;
    }
    return res + c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extend_same_chain(const int *chain, int n, int p, int q, int res)
{
    int c = 0;
    if (p < 0 || q < 0 || p >= n || q >= n) {
        return res;
    }
    if (chain[q] == chain[p] && chain[p] == -1) {
        return res;
    }

    const int org = chain[p];

    int p_work = p;
    while (p_work >= 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(p_work + 1));
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(chain + p_work),
                                              -(ptrdiff_t)sizeof(int), vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, org, vl);
        vbool32_t mmis = __riscv_vmnot_m_b32(meq, vl);
        long first = __riscv_vfirst_m_b32(mmis, vl);

        if (first < 0) {
            c += (int)vl;
            p_work -= (int)vl;
        } else {
            c += (int)first;
            p_work -= (int)first;
            break;
        }
    }

    int q_work = q;
    while (q_work < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - q_work));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(chain + q_work), vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, org, vl);
        vbool32_t mmis = __riscv_vmnot_m_b32(meq, vl);
        long first = __riscv_vfirst_m_b32(mmis, vl);

        if (first < 0) {
            c += (int)vl;
            q_work += (int)vl;
        } else {
            c += (int)first;
            q_work += (int)first;
            break;
        }
    }

    return res + c;
}
