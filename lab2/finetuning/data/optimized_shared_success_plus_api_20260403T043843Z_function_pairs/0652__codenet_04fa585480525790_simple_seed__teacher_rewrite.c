/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0652
 * Dataset record id: teacher::codenet_04fa585480525790_simple_seed::grounded_direct_v1
 * sample_id: codenet_04fa585480525790_simple_seed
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
int simple_seed(int n, int cols, int *restrict vec, int *restrict ok_out) {
    int ans = 0;
    int ok = 0;
    const int s = 2;
    const int t = 5;

    for (int i = 0; i < n; ++i) {
        int base = i * cols;
        int cri = vec[base + s];

        ok |= 1;
        vec[base + s] = -1;
        vec[base + s + 1] = -1;
        vec[base + s + 2] = -1;

        ans += cri * (t - s);
    }

    *ok_out = ok;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, int cols, int *restrict vec, int *restrict ok_out)
{
    int ans = 0;
    const int s = 2;
    const int t = 5;
    const int scale = (t - s);
    int ok = (n > 0) ? 1 : 0;

    const ptrdiff_t stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        int32_t *base = (int32_t *)(vec + (ptrdiff_t)i * (ptrdiff_t)cols + s);

        vint32m1_t vcri = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);

        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vsse32_v_i32m1(base, stride_bytes, vneg1, vl);
        __riscv_vsse32_v_i32m1(base + 1, stride_bytes, vneg1, vl);
        __riscv_vsse32_v_i32m1(base + 2, stride_bytes, vneg1, vl);

        vint32m1_t vscaled = __riscv_vmul_vx_i32m1(vcri, (int32_t)scale, vl);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vscaled, vacc, vl);

        int32_t partial = 0;
        __riscv_vse32_v_i32m1(&partial, vsum, 1);
        ans += (int)partial;

        i += (int)vl;
    }

    *ok_out = ok;
    return ans;
}
