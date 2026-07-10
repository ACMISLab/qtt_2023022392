/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3673
 * Dataset record id: teacher::codenet_8cb4b22fdeca672d_simple_seed::grounded_direct_v1
 * sample_id: codenet_8cb4b22fdeca672d_simple_seed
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
int mark_multiples_and_advance(int *flg, int n, int head) {
    int i = 2;
    while (i * head <= n) {
        flg[i * head - 1] = 1;
        ++i;
    }
    while (head <= n && flg[head - 1] == 1) {
        ++head;
    }
    return head;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_multiples_and_advance(int *flg, int n, int head)
{
    if (head > 0) {
        int last_i = n / head;
        int i = 2;
        if (last_i >= 2) {
            ptrdiff_t stride = (ptrdiff_t)head * (ptrdiff_t)sizeof(int32_t);
            while (i <= last_i) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(last_i - i + 1));
                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                int32_t *base = (int32_t *)(flg + i * head - 1);
                __riscv_vsse32_v_i32m1(base, stride, ones, vl);
                i += (int)vl;
            }
        }
    } else {
        int i = 2;
        while (i * head <= n) {
            flg[i * head - 1] = 1;
            ++i;
        }
    }

    while (head <= n && flg[head - 1] == 1) {
        ++head;
    }
    return head;
}
