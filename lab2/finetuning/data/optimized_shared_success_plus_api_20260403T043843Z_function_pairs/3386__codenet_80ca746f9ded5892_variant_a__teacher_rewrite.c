/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3386
 * Dataset record id: teacher::codenet_80ca746f9ded5892_variant_a::grounded_direct_v1
 * sample_id: codenet_80ca746f9ded5892_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int build_factor_trace(int n, unsigned char *mark, int *smallest_factor, int *trace) {
    int running = 0;
    for (int i = 0; i < n; ++i) {
        mark[i] = 0;
        smallest_factor[i] = 0;
        trace[i] = 0;
    }
    for (int i = 2; i < n; ++i) {
        if (mark[i] == 0) {
            for (int j = i; j < n; j += i) {
                if (smallest_factor[j] == 0) {
                    smallest_factor[j] = i;
                    running += i;
                } else if (smallest_factor[j] > i) {
                    running += smallest_factor[j] - i;
                    smallest_factor[j] = i;
                }
                mark[j] = 1;
            }
        } else {
            running -= (smallest_factor[i] & 1);
        }
        trace[i] = running;
    }
    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_factor_trace(int n, unsigned char *mark, int *smallest_factor, int *trace)
{
    int running = 0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(mark + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(smallest_factor + i), vz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(trace + i), vz, vl);
        i += (int)vl;
    }

    for (int i = 2; i < n; ++i) {
        if (mark[i] == 0) {
            for (int j = i; j < n; j += i) {
                if (smallest_factor[j] == 0) {
                    smallest_factor[j] = i;
                    running += i;
                } else if (smallest_factor[j] > i) {
                    running += smallest_factor[j] - i;
                    smallest_factor[j] = i;
                }
                mark[j] = 1;
            }
        } else {
            running -= (smallest_factor[i] & 1);
        }
        trace[i] = running;
    }

    return running;
}
