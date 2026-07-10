/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2912
 * Dataset record id: teacher::codenet_6b8a1b258171aa90_simple_seed::grounded_direct_v1
 * sample_id: codenet_6b8a1b258171aa90_simple_seed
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
int mycal(const int *a, int *b, int n) {
    int i = 0;
    int sum = 0;
    while (i < n) {
        int v = *(a + i) + 1;
        *(b + i) = v;
        sum += v;
        i++;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mycal(const int *a, int *b, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t n_u = (size_t)n;
    size_t i = 0;
    int tail_sum = 0;

    const size_t vl = __riscv_vsetvl_e32m1(n_u);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

    for (; i + vl <= n_u; i += vl) {
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint32m1_t vv = __riscv_vadd_vx_i32m1(va, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(b + i), vv, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vv, vl);
    }

    if (i < n_u) {
        size_t vl_tail = __riscv_vsetvl_e32m1(n_u - i);
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl_tail);
        vint32m1_t vv = __riscv_vadd_vx_i32m1(va, 1, vl_tail);
        __riscv_vse32_v_i32m1((int32_t *)(b + i), vv, vl_tail);
        for (size_t j = i; j < n_u; ++j) {
            tail_sum += b[j];
        }
    }

    vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vacc0, vl);

    int32_t partial = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&partial, vred, vl1);
    return (int)partial + tail_sum;
}
