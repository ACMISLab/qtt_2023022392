/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0940
 * Dataset record id: teacher::codenet_1d337e0c40443548_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d337e0c40443548_simple_seed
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
int push_unique_pair_keys(int *ans, int ans_len, int ans_cap, int key_ab, int key_ba) {
    int seen_ab = 0;
    int seen_ba = 0;
    for (int j = 0; j < ans_len; ++j) {
        int v = ans[j];
        seen_ab |= (v == key_ab);
        seen_ba |= (v == key_ba);
    }
    if (!seen_ab && ans_len < ans_cap) {
        ans[ans_len] = key_ab;
        ++ans_len;
    }
    if (!seen_ba && key_ab != key_ba && ans_len < ans_cap) {
        ans[ans_len] = key_ba;
        ++ans_len;
    }
    return ans_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int push_unique_pair_keys(int *ans, int ans_len, int ans_cap, int key_ab, int key_ba)
{
    int seen_ab = 0;
    int seen_ba = 0;
    const int need_ba = (key_ab != key_ba);

    for (int j = 0; j < ans_len && (!seen_ab || (need_ba && !seen_ba));) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(ans_len - j));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(ans + j), vl);

        if (!seen_ab) {
            vbool32_t m_ab = __riscv_vmseq_vx_i32m1_b32(va, key_ab, vl);
            seen_ab |= (__riscv_vcpop_m_b32(m_ab, vl) != 0);
        }

        if (need_ba && !seen_ba) {
            vbool32_t m_ba = __riscv_vmseq_vx_i32m1_b32(va, key_ba, vl);
            seen_ba |= (__riscv_vcpop_m_b32(m_ba, vl) != 0);
        }

        j += (int)vl;
    }

    if (!seen_ab && ans_len < ans_cap) {
        ans[ans_len] = key_ab;
        ++ans_len;
    }
    if (!seen_ba && key_ab != key_ba && ans_len < ans_cap) {
        ans[ans_len] = key_ba;
        ++ans_len;
    }
    return ans_len;
}
