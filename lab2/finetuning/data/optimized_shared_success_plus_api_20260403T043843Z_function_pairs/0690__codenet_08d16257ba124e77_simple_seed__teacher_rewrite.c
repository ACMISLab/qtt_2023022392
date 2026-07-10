/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0690
 * Dataset record id: teacher::codenet_08d16257ba124e77_simple_seed::grounded_direct_v1
 * sample_id: codenet_08d16257ba124e77_simple_seed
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
int simple_seed(int n, int p, int ishi_all, int *restrict temoto) {
    for (int syoki = 0; syoki < 50; ++syoki) {
        temoto[syoki] = 0;
    }

    while (1) {
        for (int i = 0; i < n; ++i) {
            if (p > 0) {
                temoto[i] += 1;
                p -= 1;
                if (p == 0) {
                    if (temoto[i] == ishi_all) {
                        return i;
                    }
                }
            } else if (p == 0) {
                p = temoto[i];
                temoto[i] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, int p, int ishi_all, int *restrict temoto)
{
    for (int syoki = 0; syoki < 50; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(50 - syoki));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(temoto + syoki, vz, vl);
        syoki += (int)vl;
    }

    while (1) {
        for (int i = 0; i < n; ) {
            if (p > 0) {
                size_t remaining = (size_t)(n - i);
                size_t want = (size_t)p;
                if (want > remaining) want = remaining;

                size_t vl = __riscv_vsetvl_e32m1(want);
                vint32m1_t v = __riscv_vle32_v_i32m1(temoto + i, vl);
                v = __riscv_vadd_vx_i32m1(v, 1, vl);
                __riscv_vse32_v_i32m1(temoto + i, v, vl);

                p -= (int)vl;
                if (p == 0) {
                    int idx = i + (int)vl - 1;
                    if (temoto[idx] == ishi_all) {
                        return idx;
                    }
                }
                i += (int)vl;
            } else if (p == 0) {
                p = temoto[i];
                temoto[i] = 0;
                i += 1;
            } else {
                i += 1;
            }
        }
    }
}
