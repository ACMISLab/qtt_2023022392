/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3840
 * Dataset record id: teacher::codenet_9330d79b206d2dc5_simple_seed::grounded_direct_v1
 * sample_id: codenet_9330d79b206d2dc5_simple_seed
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
int calc(int *arr, int n) {
    int i = 0;
    int score = 0;
    while (i < n) {
        int v = arr[i];
        int nv = (v > 0) ? (v - 1) : v;
        arr[i] = nv;
        score += nv;
        ++i;
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(int *arr, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int32_t *p = (int32_t *)(arr + i);

        vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t nv = __riscv_vadd_vx_i32m1_m(mpos, v, -1, vl);

        __riscv_vse32_v_i32m1(p, nv, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, nv, vl);

        i += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vl), vl);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, red, 1);
    return (int)sum;
}
