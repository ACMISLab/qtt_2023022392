/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4735
 * Dataset record id: teacher::codenet_b81026220b4c74e1_simple_seed::grounded_direct_v1
 * sample_id: codenet_b81026220b4c74e1_simple_seed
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
int find_balanced_pair(const int *card0, const int *card1, const int n[2], const int sum[2], int out[2]) {
    int ans1 = -1;
    int ans2 = -1;
    int t_sum = 2147483647;
    for (int i = 0; i < n[0]; ++i) {
        for (int j = 0; j < n[1]; ++j) {
            int a = card0[i];
            int b = card1[j];
            if (sum[0] - a + b == sum[1] - b + a) {
                int s = a + b;
                if (s < t_sum) {
                    t_sum = s;
                    ans1 = a;
                    ans2 = b;
                }
            }
        }
    }
    out[0] = ans1;
    out[1] = ans2;
    return ans1 != -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_balanced_pair(const int *card0, const int *card1, const int n[2], const int sum[2], int out[2])
{
    int ans1 = -1;
    int ans2 = -1;
    int t_sum = 2147483647;

    const int n0 = n[0];
    const int n1 = n[1];
    const int diff = sum[1] - sum[0];
    if ((diff & 1) != 0) {
        out[0] = -1;
        out[1] = -1;
        return 0;
    }
    const int half = diff / 2;

    for (int i = 0; i < n0; ++i) {
        const int a = card0[i];
        const int b_need = a + half;
        const int s = a + b_need;
        if (s >= t_sum) {
            continue;
        }

        const int32_t *p = (const int32_t *)card1;
        int remaining = n1;
        int found = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vb = __riscv_vle32_v_i32m1(p, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vb, b_need, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                found = 1;
                break;
            }
            p += (int)vl;
            remaining -= (int)vl;
        }

        if (found) {
            t_sum = s;
            ans1 = a;
            ans2 = b_need;
        }
    }

    out[0] = ans1;
    out[1] = ans2;
    return ans1 != -1;
}
