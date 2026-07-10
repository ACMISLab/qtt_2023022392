/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4699
 * Dataset record id: teacher::codenet_b62ecf5d53e3c6d1_simple_seed::grounded_direct_v1
 * sample_id: codenet_b62ecf5d53e3c6d1_simple_seed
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
int solve(int n, int p, int *restrict v, int *restrict cnt) {
    int found = 0;
    int index = -1;

    while (!found) {
        for (int i = 0; i < n && !found; ++i) {
            int active = 0;

            if (*cnt != 0) {
                --(*cnt);
                ++v[i];
                active = 1;
            } else if (v[i] != 0) {
                *cnt += v[i];
                v[i] = 0;
                active = 1;
            }

            if (active && v[i] == p) {
                found = 1;
                index = i;
            }
        }
    }

    return index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int n, int p, int *restrict v, int *restrict cnt)
{
    int c = *cnt;

    for (;;) {
        for (int i = 0; i < n; ) {
            if (c != 0) {
                int remaining = n - i;
                int step_total = (c > 0 && c < remaining) ? c : remaining;

                while (step_total > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)step_total);

                    vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(v + i), vl);
                    vint32m1_t inc = __riscv_vadd_vx_i32m1(vv, 1, vl);

                    vbool32_t hit = __riscv_vmseq_vx_i32m1_b32(inc, p, vl);
                    long first = __riscv_vfirst_m_b32(hit, vl);
                    if (first >= 0) {
                        size_t vl2 = (size_t)first + 1;
                        __riscv_vse32_v_i32m1((int32_t *)(v + i), inc, vl2);
                        c -= (int)vl2;
                        *cnt = c;
                        return i + (int)first;
                    }

                    __riscv_vse32_v_i32m1((int32_t *)(v + i), inc, vl);

                    i += (int)vl;
                    c -= (int)vl;
                    *cnt = c;
                    step_total -= (int)vl;
                }
            } else {
                int vi = v[i];
                if (vi != 0) {
                    c += vi;
                    v[i] = 0;
                    *cnt = c;
                }
                ++i;
            }
        }
    }
}
