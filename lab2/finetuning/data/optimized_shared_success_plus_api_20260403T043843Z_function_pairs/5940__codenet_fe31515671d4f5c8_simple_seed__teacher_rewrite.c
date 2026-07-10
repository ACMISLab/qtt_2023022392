/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5940
 * Dataset record id: teacher::codenet_fe31515671d4f5c8_simple_seed::grounded_direct_v1
 * sample_id: codenet_fe31515671d4f5c8_simple_seed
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
void simple_seed(const int *restrict n, int n_len, int *restrict dp, int *restrict dp2, int dp_len)
{
    if (dp_len <= 0) {
        return;
    }

    dp[0] = 0;
    dp2[0] = 0;

    for (int i = 0; i < n_len; ++i) {
        int ni = n[i];
        int odd = ni & 1;

        for (int j = 0; j < dp_len; ++j) {
            int can = (j - ni) >= 0;

            int old2 = dp2[j];
            int cand2 = can ? (dp2[j - ni] + 1) : old2;
            dp2[j] = odd ? ((cand2 < old2) ? cand2 : old2) : old2;

            int old = dp[j];
            int cand = can ? (dp[j - ni] + 1) : old;
            dp[j] = (cand < old) ? cand : old;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const int *restrict n, int n_len, int *restrict dp, int *restrict dp2, int dp_len)
{
    if (dp_len <= 0) {
        return;
    }

    dp[0] = 0;
    dp2[0] = 0;

    for (int i = 0; i < n_len; ++i) {
        int ni = n[i];
        int odd = ni & 1;

        if (ni < 0) {
            for (int j = 0; j < dp_len; ++j) {
                int src = j - ni;
                int can = (src >= 0) && (src < dp_len);

                int old2 = dp2[j];
                int cand2 = can ? (dp2[src] + 1) : old2;
                dp2[j] = odd ? ((cand2 < old2) ? cand2 : old2) : old2;

                int old = dp[j];
                int cand = can ? (dp[src] + 1) : old;
                dp[j] = (cand < old) ? cand : old;
            }
            continue;
        }

        if (ni == 0 || ni >= dp_len) {
            continue;
        }

        if (ni < 4) {
            if (odd) {
                for (int j = ni; j < dp_len; ++j) {
                    int old2 = dp2[j];
                    int cand2 = dp2[j - ni] + 1;
                    dp2[j] = (cand2 < old2) ? cand2 : old2;
                }
            }

            for (int j = ni; j < dp_len; ++j) {
                int old = dp[j];
                int cand = dp[j - ni] + 1;
                dp[j] = (cand < old) ? cand : old;
            }
            continue;
        }

        for (int j = ni; j < dp_len;) {
            size_t req = (size_t)(dp_len - j);
            if (req > (size_t)ni) {
                req = (size_t)ni;
            }
            size_t vl = __riscv_vsetvl_e32m4(req);

            vint32m4_t vsrc = __riscv_vle32_v_i32m4((const int32_t *)(dp + (j - ni)), vl);
            vint32m4_t vcand = __riscv_vadd_vx_i32m4(vsrc, 1, vl);
            vint32m4_t vold = __riscv_vle32_v_i32m4((const int32_t *)(dp + j), vl);
            vint32m4_t vnew = __riscv_vmin_vv_i32m4(vold, vcand, vl);
            __riscv_vse32_v_i32m4((int32_t *)(dp + j), vnew, vl);

            if (odd) {
                vint32m4_t vsrc2 = __riscv_vle32_v_i32m4((const int32_t *)(dp2 + (j - ni)), vl);
                vint32m4_t vcand2 = __riscv_vadd_vx_i32m4(vsrc2, 1, vl);
                vint32m4_t vold2 = __riscv_vle32_v_i32m4((const int32_t *)(dp2 + j), vl);
                vint32m4_t vnew2 = __riscv_vmin_vv_i32m4(vold2, vcand2, vl);
                __riscv_vse32_v_i32m4((int32_t *)(dp2 + j), vnew2, vl);
            }

            j += (int)vl;
        }
    }
}
