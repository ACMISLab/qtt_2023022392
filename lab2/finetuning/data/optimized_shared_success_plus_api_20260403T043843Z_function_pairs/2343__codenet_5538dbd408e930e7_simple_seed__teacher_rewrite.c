/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2343
 * Dataset record id: teacher::codenet_5538dbd408e930e7_simple_seed::grounded_direct_v1
 * sample_id: codenet_5538dbd408e930e7_simple_seed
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
void simple_seed_step(int nn, int isu_len, int *isu, int *queue_len)
{
    int edx = 0, edy = 0;
    for (int ii = 1; ii <= nn; ++ii) {
        while (*queue_len > 0) {
            --(*queue_len);
        }
        for (int i = 0; i < isu_len; ++i) {
            isu[i] = -1;
        }
        if (ii == 1 && isu_len > 0) {
            isu[0] = edx + edy;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_step(int nn, int isu_len, int *isu, int *queue_len)
{
    int edx = 0, edy = 0;
    for (int ii = 1; ii <= nn; ++ii) {
        if (*queue_len > 0) {
            *queue_len = 0;
        }

        if (isu_len > 0) {
            int i = 0;
            while (i < isu_len) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(isu_len - i));
                vint32m8_t vfill = __riscv_vmv_v_x_i32m8(-1, vl);
                __riscv_vse32_v_i32m8((int32_t *)(isu + i), vfill, vl);
                i += (int)vl;
            }

            if (ii == 1) {
                isu[0] = edx + edy;
            }
        }
    }
}
