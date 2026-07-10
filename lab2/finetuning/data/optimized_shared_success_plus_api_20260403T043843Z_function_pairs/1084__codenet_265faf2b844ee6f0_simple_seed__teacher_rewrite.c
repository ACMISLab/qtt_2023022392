/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1084
 * Dataset record id: teacher::codenet_265faf2b844ee6f0_simple_seed::grounded_direct_v1
 * sample_id: codenet_265faf2b844ee6f0_simple_seed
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
int cal(const int *restrict prime, int a, int b, int n) {
    int cnt = 0;
    int result = a;
    int found = 0;
    for (int i = a; !found; i += b) {
        cnt += (prime[i] != 0);
        found = (cnt == n);
        result = found ? i : result;
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cal(const int *restrict prime, int a, int b, int n)
{
    int cnt = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int i = a;

    for (;;) {
        size_t vl = vlmax;
        vint32m1_t v;

        if (b == 1) {
            v = __riscv_vle32_v_i32m1((const int32_t *)(prime + i), vl);
        } else {
            long byte_stride = (long)b * (long)sizeof(int);
            v = __riscv_vlse32_v_i32m1((const int32_t *)(prime + i), byte_stride, vl);
        }

        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        int chunk_cnt = (int)__riscv_vcpop_m_b32(m, vl);

        if (cnt + chunk_cnt < n) {
            cnt += chunk_cnt;
            i += b * (int)vl;
            continue;
        }

        int idx = i;
        for (size_t j = 0; j < vl; ++j) {
            if (prime[idx] != 0) {
                cnt++;
                if (cnt == n) {
                    return idx;
                }
            }
            idx += b;
        }

        i = idx;
    }
}
