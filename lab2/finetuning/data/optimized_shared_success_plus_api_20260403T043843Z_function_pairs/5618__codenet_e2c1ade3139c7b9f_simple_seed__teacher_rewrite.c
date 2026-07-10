/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5618
 * Dataset record id: teacher::codenet_e2c1ade3139c7b9f_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2c1ade3139c7b9f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void toggle_osen_rows(int R, int C, const int *hako, int *osen) {
    int i, j;
    for (i = 0; i < R; i++) {
        if (hako[i] == 1) {
            for (j = 0; j < C; j++) {
                if (osen[i * C + j] == 1) {
                    osen[i * C + j] = 0;
                } else {
                    osen[i * C + j] = 1;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void toggle_osen_rows(int R, int C, const int *hako, int *osen)
{
    for (int i = 0; i < R; i++) {
        if (hako[i] == 1) {
            int j = 0;
            int32_t *rowp = (int32_t *)(osen + (int)i * C);

            for (; j < C; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(C - j));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rowp + j), vl);
                vbool32_t m_is1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t out = __riscv_vmerge_vxm_i32m1(ones, 0, m_is1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(rowp + j), out, vl);
                j += (int)vl;
            }
        }
    }
}
