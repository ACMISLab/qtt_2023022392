/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4988
 * Dataset record id: teacher::codenet_c360d1b581e2daff_simple_seed::grounded_direct_v1
 * sample_id: codenet_c360d1b581e2daff_simple_seed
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
int validate_parity_stack(const int *restrict v, int n, int *restrict stack_buf) {
    int sp = 0;
    int ok = 1;

    for (int i = 0; i < n; ++i) {
        int it = v[i];
        int is_odd = it & 1;
        int has_top = sp > 0;
        int top = has_top ? stack_buf[sp - 1] : 0;
        int match = has_top & (((top | 1) == it));
        int pop = ok & is_odd & match;
        int push = ok & (is_odd ^ 1);

        ok &= (is_odd ^ 1) | match;
        stack_buf[sp] = it;
        sp += push - pop;
    }

    return ok & (sp == 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int validate_parity_stack(const int *restrict v, int n, int *restrict stack_buf)
{
    int sp = 0;
    int ok = 1;

    for (int i = 0; i < n; ) {
        if (ok) {
            int run = 0;
            while (i + run < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - (i + run)));
                vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(v + i + run), vl);
                vint32m1_t vodd = __riscv_vand_vx_i32m1(vv, 1, vl);
                vbool32_t modd = __riscv_vmseq_vx_i32m1_b32(vodd, 1, vl);
                long first_odd = __riscv_vfirst_m_b32(modd, vl);

                if (first_odd < 0) {
                    __riscv_vse32_v_i32m1((int32_t *)(stack_buf + sp + run), vv, vl);
                    run += (int)vl;
                    continue;
                }
                if (first_odd > 0) {
                    size_t evens = (size_t)first_odd;
                    __riscv_vse32_v_i32m1((int32_t *)(stack_buf + sp + run), vv, evens);
                    run += (int)evens;
                }
                break;
            }

            if (run > 0) {
                sp += run;
                i += run;
                continue;
            }
        }

        {
            int it = v[i];
            int is_odd = it & 1;
            int has_top = sp > 0;
            int top = has_top ? stack_buf[sp - 1] : 0;
            int match = has_top & (((top | 1) == it));
            int pop = ok & is_odd & match;
            int push = ok & (is_odd ^ 1);

            ok &= (is_odd ^ 1) | match;
            stack_buf[sp] = it;
            sp += push - pop;
        }
        i++;
    }

    return ok & (sp == 0);
}
