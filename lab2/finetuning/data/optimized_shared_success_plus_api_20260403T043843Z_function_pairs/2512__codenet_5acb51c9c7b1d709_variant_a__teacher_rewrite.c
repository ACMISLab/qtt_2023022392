/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2512
 * Dataset record id: teacher::codenet_5acb51c9c7b1d709_variant_a::grounded_direct_v1
 * sample_id: codenet_5acb51c9c7b1d709_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int strided_conditional_delta(const int *x, const int *y, int n, int stride, int gate)
{
    int step = stride > 0 ? stride : 1;
    int pos_sum = 0;
    int neg_sum = 0;
    int neutral_sum = 0;

    for (int i = 0; i < n; i += step) {
        int diff = *(y + i) - *(x + i);
        if (diff > gate) {
            pos_sum += diff;
        } else if (diff < -gate) {
            neg_sum += -diff;
        } else {
            neutral_sum += diff;
        }
    }

    return pos_sum - neg_sum + neutral_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_delta(const int *x, const int *y, int n, int stride, int gate)
{
    int step = stride > 0 ? stride : 1;
    (void)gate;

    if (n <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    const int32_t *x32 = (const int32_t *)x;
    const int32_t *y32 = (const int32_t *)y;

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    for (;;) {
        int remaining = n - i;
        if (remaining <= 0) {
            break;
        }
        int rem_elems = (remaining + step - 1) / step;
        if ((size_t)rem_elems < vl) {
            break;
        }

        const int32_t *x_base = x32 + i;
        const int32_t *y_base = y32 + i;

        vint32m1_t vx = __riscv_vlse32_v_i32m1(x_base, byte_stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1(y_base, byte_stride, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vy, vx, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vdiff, vl);

        i += step * (int)vl;
    }

    int scalar_sum = 0;
    for (; i < n; i += step) {
        scalar_sum += y[i] - x[i];
    }

    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, v0, vl);
    int32_t vec_sum = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&vec_sum, vred, vl1);

    return (int)vec_sum + scalar_sum;
}
