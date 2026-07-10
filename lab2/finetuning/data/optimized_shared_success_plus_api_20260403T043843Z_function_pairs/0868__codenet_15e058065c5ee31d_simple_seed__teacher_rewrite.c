/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0868
 * Dataset record id: teacher::codenet_15e058065c5ee31d_simple_seed::grounded_direct_v1
 * sample_id: codenet_15e058065c5ee31d_simple_seed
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
int simple_seed(int n, int m, int *restrict me) {
    int cur = 0;
    int left = m;
    int result = -1;

    while (result < 0) {
        if (cur == n) {
            cur = 0;
        }

        if (left == 1 && me[cur] == (m - 1)) {
            result = cur;
        } else {
            if (left == 0) {
                left = me[cur];
                me[cur] = 0;
            } else {
                left--;
                me[cur]++;
            }
            cur++;
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, int m, int *restrict me)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    int cur = 0;
    int left = m;
    int result = -1;
    int32_t *me32 = (int32_t *)me;

    while (result < 0) {
        if (cur == n) {
            cur = 0;
        }

        if (left > 1) {
            int max_k = n - cur;
            int k = left - 1;
            if (k > max_k) k = max_k;

            int idx = cur;
            int end = cur + k;
            while (idx < end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - idx));
                vint32m1_t v = __riscv_vle32_v_i32m1(me32 + idx, vl);
                v = __riscv_vadd_vx_i32m1(v, 1, vl);
                __riscv_vse32_v_i32m1(me32 + idx, v, vl);
                idx += (int)vl;
            }

            left -= k;
            cur += k;
            continue;
        }

        if (left == 1 && me[cur] == (m - 1)) {
            result = cur;
            break;
        }

        if (left == 0) {
            left = me[cur];
            me[cur] = 0;
        } else {
            left--;
            me[cur]++;
        }
        cur++;
    }

    return result;
}
